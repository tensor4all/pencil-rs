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

Every final stages its kernel checks, allocation gates, native reads, and MPI collectives strictly
in Rust execution order: late buffers, slices, broadcast bytes, and downstream kernel results are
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

private lemma usize_lt_2_64 (x : Std.Usize) : x.val < 2 ^ 64 := by
  have h1 := usize_val_le_max x
  have h2 := usize_max_le
  omega

private lemma listN_eq_of_toList_eq {α : Type} :
    ∀ {n : ℕ} {a b : Aeneas.Data.ListN.ListN α n}, a.toList = b.toList → a = b
  | 0, .nil, .nil, _ => rfl
  | _ + 1, .cons x xs, .cons y ys, h => by
    simp only [Aeneas.Data.ListN.ListN.toList, List.cons.injEq] at h
    rw [h.1, listN_eq_of_toList_eq h.2]

private lemma phase_step (sem : MpiSemantics k) (localOk : Fin k → Bool) (r : Fin k) :
    ∃ w : Fin k → Std.I32,
      (∀ s, phase_word (localOk s) = ok (w s)) ∧
      ∀ red : Std.I32,
        [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ (okB = true ↔ ∀ s, localOk s = true) := by
  obtain ⟨w, hw, hrest⟩ := phase_final sem localOk r
  exact ⟨w, hw, fun red hred => ⟨Agreement.phase localOk, hrest red hred, Agreement.phase_iff localOk⟩⟩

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

/-- Local kernel-level relation between `v1_declared_header_len`, `v1_prefix_check`,
`v1_expected_header_len`, and `V1File.lengthOk`, reached only after `v1_prefix_in_file` and
`v1_check_identity` accept. -/
private lemma catalog_lengthOk_local (pfx : Array Std.U8 96#usize) (file_size : Std.U64)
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
        ∀ hdr : List Std.U8, hdr.length = hl.val → hdr.take 96 = pfx.val →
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
        · right; omega
      · rw [ite_eq_right h2] at hdv; cases hdv
  · intro hl hdo
    subst hdo
    simp only [resultVal, v1DeclaredSpec] at hdv
    by_cases h1 : Usize.max < fields.header_len.val
    · rw [ite_eq_left h1] at hdv; cases hdv
    · rw [ite_eq_right h1] at hdv
      by_cases h2 : fields.header_len.val < 96 ∨ 1024 * 1024 < fields.header_len.val ∨
          file_size.val < fields.header_len.val
      · rw [ite_eq_left h2] at hdv; cases hdv
      · rw [ite_eq_right h2] at hdv
        simp only [core.result.Result.Ok.injEq] at hdv
        obtain ⟨fields', a, b, d, hread', ha, hb, hd, hrb, hlenOk⟩ :=
          lengthOk_final pfx file_size.val global extra grid perm sup ret true
        rw [hread, ok.injEq] at hread'; subst hread'
        refine ⟨hdv, by omega, by omega, by omega, fun _ _ _ =>
          ⟨a, b, d, ha, hb, hd, ?_, ?_⟩⟩
        · intro hfalse
          have hrb' := hrb hfalse
          exact ⟨hrb', by rw [hrb']; rfl⟩
        · intro htrue
          obtain ⟨len, hlenE, hiff⟩ := hlenOk htrue
          exact ⟨len, hlenE, hiff, fun he => by rw [he]; rfl⟩

/-- **`HeaderDecisions.V1File.lengthOk`** at `catalog::read_mpi_catalog` (`domain=all`):
stages the actual entry guards of `read_mpi_catalog` in Rust execution order before binding
`catalog_lengthOk_local`:
1. `v1_prefix_in_file(file_size)`: if `false` (`file_size < 96`), `read_mpi_catalog` returns
   `Malformed("header")` before reading the prefix or calling `v1_header_len`.
2. `v1_header_len(&pre, file_size)` runs `v1_check_identity` FIRST (`check_v1_magic_and_version`,
   `read_v1_commit_word`, `commit_state`): if `catalogIdentityOf m s_com ≠ .ok ()` (e.g. a
   128-byte zero fixture), `v1_header_len` returns `Malformed("header")` BEFORE
   `v1_declared_header_len` is called.
3. Only when identity accepts does `v1_header_len` run `read_v1_prefix_fields` and
   `v1_declared_header_len`: rejecting `header_len > usize::MAX` (`Malformed("header")`,
   `lengthOk = false`), `header_len < 96 ∨ header_len > 1 MiB` (`Malformed("header bounds")`,
   `lengthOk = false`), or `file_size < header_len` (`Malformed("header bounds")`).
4. Only when `v1_declared_header_len` accepts (`Ok hl`) AND `read_at(0, hl)` delivers a full
   header `hdr` (`hdr.length = hl`, `hdr.take 96 = pfx`) does `decode_v1_catalog -> parse_prefix`
   run `combined_rank_in_range`, `v1_ranks_valid`, `v1_prefix_check`, and `v1_expected_header_len`,
   where `d = .Err .HeaderLength ↔ V1File.lengthOk = false` (`Malformed("header bounds")`). -/
theorem catalog_lengthOk_final (file_size : Std.U64) (global extra grid perm : List ℕ)
    (sup ret : Std.U64) :
    ∃ pin, v1_prefix_in_file file_size = ok pin ∧
      (pin = false → file_size.val < 96 ∧
        ∀ pfx : Array Std.U8 96#usize,
          (v1FileOf pfx file_size.val global extra grid perm).size < 96) ∧
      (pin = true → 96 ≤ file_size.val ∧
        ∀ pfx : Array Std.U8 96#usize,
          ∃ m w s_com,
            check_v1_magic_and_version pfx = ok m ∧
            read_v1_commit_word pfx = ok w ∧
            SchemaKernel.commit_state w = ok s_com ∧
            (catalogIdentityOf m s_com ≠ .ok () →
              catalogIdentityOf m s_com = .error (.malformed .header)) ∧
            (catalogIdentityOf m s_com = .ok () →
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
                  ∀ hdr : List Std.U8, hdr.length = hl.val → hdr.take 96 = pfx.val →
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
                        catalogCheckOf fields.type_code.val d = .error (.malformed .headerBounds)))))) := by
  have hpin := V1HeaderRefinement.v1_prefix_in_file_eq file_size
  refine ⟨decide (96 ≤ file_size.val), hpin, ?_, ?_⟩
  · intro hf
    have hlt : file_size.val < 96 := by
      have := of_decide_eq_false hf; omega
    exact ⟨hlt, fun _ => hlt⟩
  · intro ht
    have hge : 96 ≤ file_size.val := of_decide_eq_true ht
    refine ⟨hge, fun pfx => ?_⟩
    have hm := check_v1_magic_and_version_spec pfx
    obtain ⟨w, hw, -⟩ := MpiProtocolKernelRefinement.read_v1_commit_word_spec pfx
    obtain ⟨s_com, hs_com, -⟩ := SchemaKernelRefinement.commit_state_refines_commitState w
    refine ⟨_, w, s_com, hm, hw, hs_com, ?_, ?_⟩
    · intro hne
      unfold catalogIdentityOf at hne ⊢
      split_ifs at hne ⊢ <;> try rfl
      cases s_com <;> simp at hne ⊢
    · intro _
      exact catalog_lengthOk_local pfx file_size global extra grid perm sup ret

/-! ## 2. Exact runtime outcome types for `catalog::read_mpi_catalog` -/

/-- Exact runtime outcome of `catalog::read_mpi_catalog` across header validation, `agree_bytes`
file-size agreement, heap-allocation failures, and `with_catalog_file`'s closing agreement. -/
inductive CatalogAllocOutcome where
  | ok
  | checkErr (err : HeaderError)
  | descriptorMismatch
  | sizeConversionDivergence32
  | allocMetaPrecondition
  | allocFailed (requested : ℕ)
  | resultValidationPrecondition
  deriving DecidableEq

/-- Lift a `HeaderDecisions.Check` result into `CatalogAllocOutcome`. -/
def CatalogAllocOutcome.ofCheck : Check → CatalogAllocOutcome
  | .ok () => .ok
  | .error e => .checkErr e

/-- `with_catalog_file` closing agreement (`catalog.rs:242-253`):
```rust
let agreement = agree(c, r.is_ok(), "catalog result validation");
finish_resources(c, d, f, None);
if r.is_ok() { agreement?; }
r
```
When rank `r`'s local body returned `Ok`, a failed closing agreement (`endOk = false`) turns its
result into `CollectivePrecondition("catalog result validation")`; any local `Err` is returned
unchanged regardless of `endOk`. -/
def finishCatalogResult (localOut : Fin k → CatalogAllocOutcome) (endOk : Bool) (r : Fin k) :
    CatalogAllocOutcome :=
  match localOut r with
  | .ok => if endOk then .ok else .resultValidationPrecondition
  | err => err

/-- Local outcome of the four `read_vec` reservations in `decode_inner` (`mpi_io.rs:1880-1897`),
evaluated BEFORE any decoded slices or array validation exist. -/
def readVecAllocFailure (n er gr : ℕ) (allocG allocE allocGr allocP : Bool) :
    Option CatalogAllocOutcome :=
  if !allocG then some (.allocFailed (n * 8))
  else if !allocE then some (.allocFailed (er * 8))
  else if !allocGr then some (.allocFailed (gr * 8))
  else if !allocP then some (.allocFailed (n * 8))
  else none

private lemma readVecAllocFailure_eq_none_iff (n er gr : ℕ) (aG aE aGr aP : Bool) :
    readVecAllocFailure n er gr aG aE aGr aP = none ↔
      aG = true ∧ aE = true ∧ aGr = true ∧ aP = true := by
  unfold readVecAllocFailure
  cases aG <;> cases aE <;> cases aGr <;> cases aP <;> simp

private lemma readVecAllocFailure_some_ne_ok (n er gr : ℕ) (aG aE aGr aP : Bool)
    (err : CatalogAllocOutcome) (h : readVecAllocFailure n er gr aG aE aGr aP = some err) :
    err ≠ .ok := by
  unfold readVecAllocFailure at h
  cases aG <;> cases aE <;> cases aGr <;> cases aP <;> simp at h <;> subst h <;> simp

omit [NeZero k] in
/-- Helper: prove `v1_catalog_size` 32-bit mixed conversion split facts. -/
private lemma v1_catalog_size_split_facts (native : Fin k → Std.I64)
    (hnat : ∀ s, 0 ≤ (native s).val) (szOpt : Fin k → Option Std.Usize)
    (hszOpt : ∀ s, v1_catalog_size (native s) = ok (szOpt s))
    (hnone : ∃ s, szOpt s = none) (hsome : ∃ t, (szOpt t).isSome) :
    Usize.max < 2 ^ 63 - 1 ∧
      (∃ s, Usize.max < (native s).val.toNat ∧
        ∀ (pfx : Array Std.U8 96#usize) G E GR P,
          (v1FileOf pfx (native s).val.toNat G E GR P).catalog = .error (.malformed .size)) ∧
      (∃ t, (native t).val.toNat ≤ Usize.max) ∧
      (∃ s t, (native s).val ≠ (native t).val) := by
  obtain ⟨s, hs⟩ := hnone
  obtain ⟨t, ht⟩ := hsome
  obtain ⟨o_s, ho_s, hm_s⟩ := v1_catalog_size_eq (native s) (hnat s)
  rw [hszOpt s, ok.injEq] at ho_s; subst ho_s
  obtain ⟨o_t, ho_t, hm_t⟩ := v1_catalog_size_eq (native t) (hnat t)
  rw [hszOpt t, ok.injEq] at ho_t; subst ho_t
  have hgt : Usize.max < (native s).val.toNat := by
    by_contra hle
    rw [not_lt] at hle
    rw [hs, ite_eq_left hle] at hm_s
    cases hm_s
  have hle : (native t).val.toNat ≤ Usize.max := by
    by_contra hgt'
    rw [not_le] at hgt'
    rw [ite_eq_right (not_le.mpr hgt')] at hm_t
    cases hst : szOpt t with
    | none => rw [hst] at ht; cases ht
    | some v => rw [hst] at hm_t; cases hm_t
  have hbound : (native s).val < 2 ^ 63 := by
    have := (native s).hBounds
    have h64 : (2 : ℤ) ^ (UScalarTy.U64.numBits - 1) = 2 ^ 63 := by decide
    have h := (native s).hBounds
    simpa [IScalar.max] using h.2
  have hnat_lt : (native s).val.toNat ≤ 2 ^ 63 - 1 := by
    have := hnat s; omega
  obtain ⟨o_s', ho_s', hcat_none, -⟩ := catalog_local_final (native s) (hnat s)
  rw [hszOpt s, ok.injEq] at ho_s'; subst ho_s'
  refine ⟨by omega, ⟨s, hgt, hcat_none hs⟩, ⟨t, hle⟩, ⟨s, t, ?_⟩⟩
  have hns := hnat s; have hnt := hnat t
  omega

/-- Helper: `agree_bytes` on the 8-byte little-endian file size `file_size.to_le_bytes()`. -/
private lemma catalog_agree_file_size (sem : MpiSemantics k) (sz : Fin k → Std.Usize) (r : Fin k)
    (lenSlice : Fin k → Slice Std.U64) (hlenW : ∀ s, wireU64 (lenSlice s) = [8])
    (minL maxL : Slice Std.U64)
    (hminL : wireU64 minL = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r)
    (hmaxL : wireU64 maxL = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r)
    (szBytes : Fin k → Slice Std.U8) (hszB : ∀ s, toBytes (szBytes s) = le64 (sz s).val)
    (minC maxC : Slice Std.U8)
    (hminC : wireU8 minC = sem.allreduceMin (fun s => wireU8 (szBytes s)) r)
    (hmaxC : wireU8 maxC = sem.allreduceMax (fun s => wireU8 (szBytes s)) r) :
    values_equal_u64 minL maxL = ok true ∧
    ∃ chunks : Std.Usize, agreement_chunk_count 8#usize = ok chunks ∧ chunks.val = 1 ∧
    ∃ stop : Std.Usize, agreement_chunk_bounds 8#usize 0#usize = ok (0#usize, stop) ∧ stop.val = 8 ∧
    ∃ eq8 : Bool, bytes_equal_u8 minC maxC = ok eq8 ∧
      (eq8 = true ↔ ∀ s, sz s = sz r) := by
  have hszLen : ∀ s, (szBytes s).length = 8 := fun s => by
    have h := congrArg List.length (hszB s)
    rw [toBytes_length, le64_length] at h; exact h
  have hlenSlice : ∀ s, wireU64 (lenSlice s) = [((szBytes s).length : ℤ)] := fun s => by
    rw [hlenW s, hszLen s]; rfl
  obtain ⟨lenEq, hlenEq, hagree⟩ := agreeBytes_final sem szBytes r lenSlice hlenSlice minL maxL hminL hmaxL
  have hlenEqT : lenEq = true := by
    cases hle : lenEq
    · exfalso
      have hveq := valuesEqual_final (K := 1) sem lenSlice (fun s => by
        have := congrArg List.length (hlenW s); rwa [AgreementProtocolRefinement.wireU64, List.length_map] at this)
        r minL maxL hminL hmaxL
      rw [hlenEq, ok.injEq] at hveq
      have hfalse : ¬ Agreement.valuesEqual (fun s (i : Fin 1) => ((lenSlice s).val[i.val]!).val) := by
        intro h; rw [decide_eq_true h, hle] at hveq; cases hveq
      apply hfalse
      rw [Agreement.valuesEqual_iff]
      intro s t; funext i; fin_cases i
      have hs := congrArg (fun l => l.getD 0 0) (hlenW s)
      have ht := congrArg (fun l => l.getD 0 0) (hlenW t)
      have hget : ∀ u : Fin k, (wireU64 (lenSlice u)).getD 0 0 = (((lenSlice u).val[0]!).val : ℤ) := fun u => by
        unfold wireU64
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
        cases (lenSlice u).val[0]? <;> rfl
      rw [hget s] at hs; rw [hget t] at ht
      exact Int.ofNat.inj (hs.trans ht.symm)
    · rfl
  rw [hlenEqT] at hlenEq hagree
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hagree
  obtain ⟨_, cnt, hcnt, hcntVal, hchunks, _⟩ := hagree
  have hlen8 : Slice.len (szBytes r) = 8#usize := UScalar.eq_of_val_eq (by simpa [Slice.len_val] using hszLen r)
  rw [hlen8] at hcnt
  have hcnt1 : cnt.val = 1 := by rw [hcntVal, hszLen r]
  have h0lt : (0#usize).val < cnt.val := by rw [hcnt1]; decide
  obtain ⟨start, stop, hbnd, hstart, hstop, -, hchunk0⟩ := hchunks 0#usize h0lt (fun _ hj => by simp at hj)
  rw [hlen8] at hbnd
  have hstart0 : start = 0#usize := UScalar.eq_of_val_eq (by rw [hstart]; rfl)
  subst hstart0
  have hstop8 : stop.val = 8 := by rw [hstop, hszLen r]; decide
  have htake : ∀ s, toBytes (szBytes s) = ((toBytes (szBytes s)).drop (0#usize).val).take (stop.val - (0#usize).val) := fun s => by
    have h0v : (0#usize).val = 0 := rfl
    rw [h0v, hstop8, Nat.sub_zero, List.drop_zero, List.take_of_length_le (by rw [toBytes_length, hszLen s])]
  obtain ⟨eq8, heq8, heq8Iff, _⟩ := hchunk0 szBytes htake minC maxC hminC hmaxC
  refine ⟨hlenEq, cnt, hcnt, hcnt1, stop, hbnd, hstop8, eq8, heq8, ?_⟩
  constructor
  · intro ht s
    have hbyte : ∀ i : Fin 8, (toBytes (szBytes s))[i.val]! = (toBytes (szBytes r))[i.val]! := by
      intro i
      have hilt : i.val < min 512 ((szBytes r).length - (0#usize).val * 512) := by
        rw [hszLen r]; change i.val < min 512 (8 - 0 * 512); omega
      have hci := heq8Iff.mp ht i.val hilt
      have h0 : (0#usize).val * 512 + i.val = i.val := by simp
      simp only [h0] at hci
      have hle_s : (univ.inf' univ_nonempty fun x => (List.getD (toBytes (szBytes x)) i.val 0).toNat) ≤
          ((toBytes (szBytes s)).getD i.val 0).toNat := Finset.inf'_le _ (Finset.mem_univ s)
      have hge_s : ((toBytes (szBytes s)).getD i.val 0).toNat ≤
          univ.sup' univ_nonempty fun x => (List.getD (toBytes (szBytes x)) i.val 0).toNat :=
        Finset.le_sup' (fun x => (List.getD (toBytes (szBytes x)) i.val 0).toNat) (Finset.mem_univ s)
      have hle_r : (univ.inf' univ_nonempty fun x => (List.getD (toBytes (szBytes x)) i.val 0).toNat) ≤
          ((toBytes (szBytes r)).getD i.val 0).toNat := Finset.inf'_le _ (Finset.mem_univ r)
      have hge_r : ((toBytes (szBytes r)).getD i.val 0).toNat ≤
          univ.sup' univ_nonempty fun x => (List.getD (toBytes (szBytes x)) i.val 0).toNat :=
        Finset.le_sup' (fun x => (List.getD (toBytes (szBytes x)) i.val 0).toNat) (Finset.mem_univ r)
      have heqNat : ((toBytes (szBytes s)).getD i.val 0).toNat =
          ((toBytes (szBytes r)).getD i.val 0).toNat := by omega
      have heqU8 := UInt8.toNat_inj.mp heqNat
      rw [List.getElem!_eq_getElem?_getD, List.getElem!_eq_getElem?_getD]
      rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD] at heqU8
      exact heqU8
    have hbytesEq : toBytes (szBytes s) = toBytes (szBytes r) := by
      apply List.ext_getElem (by rw [toBytes_length, toBytes_length, hszLen s, hszLen r])
      intro i hi1 hi2
      have hb := hbyte ⟨i, by rw [toBytes_length, hszLen s] at hi1; exact hi1⟩
      simpa [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using hb
    rw [hszB s, hszB r] at hbytesEq
    exact UScalar.eq_of_val_eq (le64_inj (usize_lt_2_64 _) (usize_lt_2_64 _) hbytesEq)
  · intro hall
    apply heq8Iff.mpr
    intro i hi
    have hfn : (fun x => (List.getD (toBytes (szBytes x)) ((0#usize).val * 512 + i) 0).toNat) =
        fun _ => (List.getD (toBytes (szBytes r)) ((0#usize).val * 512 + i) 0).toNat := by
      funext x; rw [hszB x, hszB r, hall x]
    rw [hfn]
    simp [Finset.inf'_const, Finset.sup'_const]

/-! ## 3. `V1File.catalog` composed (`reads-and-alloc-ok`, Row 2) -/

/-- **`HeaderDecisions.V1File.catalog`** composed protocol at `catalog::read_mpi_catalog`
(`observation=composed`, `domain=reads-and-alloc-ok`):
Composes `V1HeaderRefinement.catalog_local_final` with `MpiSemantics` collectives strictly in
Rust execution order (`catalog.rs:242-287`):
1. `MPI_File_get_size` agreement (`agree` = `phase_word` + `allreduceMin` + `phase_passed`).
2. `v1_catalog_size(native s)` on every rank — covering ALL THREE exhaustive cases:
   - all `none`: every rank returns `Malformed("size")` and agrees `false` in `with_catalog_file`;
   - mixed 32-bit straddling split (`(∃ s, szOpt s = none) ∧ (∃ t, (szOpt t).isSome)`): provably
     impossible on 64-bit (`Usize.max < 2^63 - 1`) and impossible whenever `MPI_File_get_size`
     returns uniform sizes across ranks (`∃ s t, native s ≠ native t`), with failing ranks exiting
     to `with_catalog_file`'s closing `agree` (`Malformed("size")`) while converting ranks enter
     `agree_bytes` (`CatalogAllocOutcome.sizeConversionDivergence32`);
   - all `some`: proceeds to `agree_bytes(c, &file_size.to_le_bytes())`.
3. `agree_bytes`: length `values_equal_u64` + 1-chunk `agreement_chunk_count`/`bounds`/`bytes_equal_u8`:
   disagreement returns `CollectiveDescriptorMismatch` and closes with `agree(false)`; agreement
   proves `∀ s, sz s = sz r ∧ native s = native r`.
4. `v1_prefix_in_file`, `read_at(0, 96)` (`bcast 0`), `v1_header_len` (identity → declared length),
   `read_at(0, hl)` (`bcast 0`), `decode_v1_catalog` (ranks/type/offset → reserved/tail → arrays →
   provenance), and `with_catalog_file`'s closing `agree(c, r.is_ok(), "catalog result validation")`. -/
theorem catalog_composed_final (sem : MpiSemantics k) (native : Fin k → Std.I64)
    (hnat : ∀ s, 0 ≤ (native s).val) (r : Fin k) :
    -- Stage 1: agree(c, native_size.is_ok(), "MPI_File_get_size")
    ∃ wGetSz : Fin k → Std.I32,
      (∀ s, phase_word true = ok (wGetSz s)) ∧
      ∀ redGetSz : Std.I32,
        [redGetSz.val] = sem.allreduceMin (fun s => [(wGetSz s).val]) r →
        ∃ getSzOk, phase_passed redGetSz = ok getSzOk ∧ getSzOk = true ∧
        -- Stage 2: v1_catalog_size per rank (3 exhaustive cases)
        ∃ szOpt : Fin k → Option Std.Usize,
          (∀ s, v1_catalog_size (native s) = ok (szOpt s)) ∧
          -- Case 2a: all ranks overflow usize -> Malformed("size") + closing agree(false)
          ((∀ s, szOpt s = none) →
            (∀ (pfx : Array Std.U8 96#usize) G E GR P,
              (v1FileOf pfx (native r).val.toNat G E GR P).catalog = .error (.malformed .size)) ∧
            ∃ wEnd : Fin k → Std.I32,
              (∀ s, phase_word false = ok (wEnd s)) ∧
              ∀ redEnd : Std.I32,
                [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                finishCatalogResult (fun _ => .checkErr (.malformed .size)) endOk r =
                  .checkErr (.malformed .size)) ∧
          -- Case 2b: mixed 32-bit straddling conversion (impossible on 64-bit or uniform native sizes)
          (((∃ s, szOpt s = none) ∧ (∃ t, (szOpt t).isSome)) →
            Usize.max < 2 ^ 63 - 1 ∧
            (∃ s, Usize.max < (native s).val.toNat ∧
              ∀ (pfx : Array Std.U8 96#usize) G E GR P,
                (v1FileOf pfx (native s).val.toNat G E GR P).catalog = .error (.malformed .size)) ∧
            (∃ t, (native t).val.toNat ≤ Usize.max) ∧
            (∃ s t, (native s).val ≠ (native t).val)) ∧
          -- Case 2c: all ranks convert -> Stage 3: agree_bytes(c, &file_size.to_le_bytes())
          (∀ sz : Fin k → Std.Usize, (∀ s, szOpt s = some (sz s)) →
            (∀ s, (sz s).val = (native s).val.toNat) ∧
            ∀ (lenSlice : Fin k → Slice Std.U64),
              (∀ s, wireU64 (lenSlice s) = [8]) →
              ∀ (minL maxL : Slice Std.U64),
                wireU64 minL = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                wireU64 maxL = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                ∀ (szBytes : Fin k → Slice Std.U8),
                  (∀ s, toBytes (szBytes s) = le64 (sz s).val) →
                  ∀ (minC maxC : Slice Std.U8),
                    wireU8 minC = sem.allreduceMin (fun s => wireU8 (szBytes s)) r →
                    wireU8 maxC = sem.allreduceMax (fun s => wireU8 (szBytes s)) r →
                    values_equal_u64 minL maxL = ok true ∧
                    ∃ chunks : Std.Usize, agreement_chunk_count 8#usize = ok chunks ∧ chunks.val = 1 ∧
                    ∃ stop : Std.Usize, agreement_chunk_bounds 8#usize 0#usize = ok (0#usize, stop) ∧ stop.val = 8 ∧
                    ∃ eq8 : Bool, bytes_equal_u8 minC maxC = ok eq8 ∧
                      (eq8 = true ↔ ∀ s, sz s = sz r) ∧
                      -- Size disagreement -> CollectiveDescriptorMismatch + closing agree(false)
                      (eq8 = false →
                        (∃ s t, (native s).val ≠ (native t).val) ∧
                        ∃ wEnd : Fin k → Std.I32,
                          (∀ s, phase_word false = ok (wEnd s)) ∧
                          ∀ redEnd : Std.I32,
                            [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                            ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                            finishCatalogResult (fun _ => .descriptorMismatch) endOk r =
                              .descriptorMismatch) ∧
                      -- Size agreed -> Stage 4: v1_prefix_in_file
                      (eq8 = true →
                        (∀ s, (native s).val = (native r).val) ∧
                        ∃ pin, v1_prefix_in_file (UScalar.cast .U64 (sz r)) = ok pin ∧
                          (pin = false →
                            (∀ (pfx : Array Std.U8 96#usize) G E GR P,
                              (v1FileOf pfx (native r).val.toNat G E GR P).catalog =
                                .error (.malformed .header)) ∧
                            ∃ wEnd : Fin k → Std.I32,
                              (∀ s, phase_word false = ok (wEnd s)) ∧
                              ∀ redEnd : Std.I32,
                                [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                finishCatalogResult (fun _ => .checkErr (.malformed .header)) endOk r =
                                  .checkErr (.malformed .header)) ∧
                          -- Stage 5: read_at(0, 96) + bcast 0
                          (pin = true →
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
                                      (∀ s, pfxOut s = pfxIn 0) ∧
                                      -- Stage 6: v1_header_len (identity -> declared length)
                                      ∃ fields m w s_com decl,
                                        check_v1_magic_and_version (pfxOut r) = ok m ∧
                                        read_v1_commit_word (pfxOut r) = ok w ∧
                                        SchemaKernel.commit_state w = ok s_com ∧
                                        read_v1_prefix_fields (pfxOut r) = ok fields ∧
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
                                              ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                              finishCatalogResult
                                                (fun _ => CatalogAllocOutcome.ofCheck
                                                  ((catalogIdentityOf m s_com).bind (fun _ => declaredOf decl)))
                                                endOk r =
                                                CatalogAllocOutcome.ofCheck
                                                  ((catalogIdentityOf m s_com).bind (fun _ => declaredOf decl))) ∧
                                        -- Stage 7: read_at(0, hl) + bcast 0
                                        ((catalogIdentityOf m s_com).bind (fun _ => declaredOf decl) = .ok () →
                                          ∃ hl, decl = .Ok hl ∧ hl.val = fields.header_len.val ∧
                                            96 ≤ hl.val ∧ hl.val ≤ 1024 * 1024 ∧ hl.val ≤ (sz r).val ∧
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
                                                              ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                                              finishCatalogResult
                                                                (fun _ => CatalogAllocOutcome.ofCheck
                                                                  (catalogCheckOf fields.type_code.val d))
                                                                endOk r =
                                                                CatalogAllocOutcome.ofCheck
                                                                  (catalogCheckOf fields.type_code.val d)) ∧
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
                                                                  ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                                                  finishCatalogResult (fun _ => .checkErr (.malformed .tail)) endOk r =
                                                                    .checkErr (.malformed .tail)) ∧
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
  have phaseErr : ∀ e : CatalogAllocOutcome, e ≠ .ok →
      ∃ w : Fin k → Std.I32, (∀ s, phase_word false = ok (w s)) ∧
        ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
          ∃ okB, phase_passed red = ok okB ∧ okB = false ∧
            finishCatalogResult (fun _ => e) okB r = e := by
    intro e he
    obtain ⟨w, hw, hrest⟩ := phaseConst false
    refine ⟨w, hw, fun red hred => ?_⟩
    obtain ⟨okB, hokB, hf⟩ := hrest red hred
    exact ⟨okB, hokB, hf, by cases e <;> simp [finishCatalogResult] at he ⊢⟩
  obtain ⟨wGetSz, hwGetSz, hGetSz⟩ := phaseConst true
  refine ⟨wGetSz, hwGetSz, fun redGetSz hredGetSz => ?_⟩
  obtain ⟨getSzOk, hgetSzOk, hgetSzT⟩ := hGetSz redGetSz hredGetSz
  choose szOpt hszOpt hszMap using fun s => v1_catalog_size_eq (native s) (hnat s)
  refine ⟨getSzOk, hgetSzOk, hgetSzT, szOpt, hszOpt, ?_, ?_, ?_⟩
  · intro hallNone
    obtain ⟨o, ho, hnone, -⟩ := catalog_local_final (native r) (hnat r)
    rw [hszOpt r, ok.injEq] at ho; subst ho
    exact ⟨hnone (hallNone r), phaseErr (.checkErr (.malformed .size)) (by simp)⟩
  · rintro ⟨hnone, hsome⟩
    exact v1_catalog_size_split_facts native hnat szOpt hszOpt hnone hsome
  · intro sz hszSome
    have hszVal : ∀ s, (sz s).val = (native s).val.toNat := fun s => by
      obtain ⟨o, ho, -, hsome⟩ := catalog_local_final (native s) (hnat s)
      rw [hszOpt s, ok.injEq] at ho; subst ho
      exact (hsome (sz s) (hszSome s)).1
    refine ⟨hszVal, fun lenSlice hlenW minL maxL hminL hmaxL szBytes hszB minC maxC hminC hmaxC => ?_⟩
    obtain ⟨h1, chunks, hchunks, hch1, stop, hcbEq, hspEq, eq8, heq8, heq8Iff⟩ :=
      catalog_agree_file_size sem sz r lenSlice hlenW minL maxL hminL hmaxL szBytes hszB minC maxC hminC hmaxC
    refine ⟨h1, chunks, hchunks, hch1, stop, hcbEq, hspEq, eq8, heq8, heq8Iff, ?_, ?_⟩
    · intro heqF
      refine ⟨?_, phaseErr .descriptorMismatch (by simp)⟩
      by_contra hno
      push Not at hno
      have hall : ∀ s, sz s = sz r := fun s =>
        UScalar.eq_of_val_eq (by rw [hszVal s, hszVal r, hno s r])
      have := heq8Iff.mpr hall; rw [heqF] at this; cases this
    · intro heqT
      have hszEq : ∀ s, sz s = sz r := heq8Iff.mp heqT
      have hnatEq : ∀ s, (native s).val = (native r).val := fun s => by
        have h1' := hszVal s; have h2' := hszVal r
        rw [hszEq s] at h1'
        have hn1 := hnat s; have hn2 := hnat r
        omega
      obtain ⟨o, ho, -, hsome⟩ := catalog_local_final (native r) (hnat r)
      rw [hszOpt r, ok.injEq] at ho; subst ho
      obtain ⟨-, pin, hpin, hpinF, hpinT⟩ := hsome (sz r) (hszSome r)
      refine ⟨hnatEq, pin, hpin, fun hpf => ⟨hpinF hpf, phaseErr (.checkErr (.malformed .header)) (by simp)⟩,
        fun hpt => ?_⟩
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
      refine ⟨hpfxEq, fields, m, w, s_com, decl,
        by rw [hpfxEq r]; exact hm, by rw [hpfxEq r]; exact hw, hs_com,
        by rw [hpfxEq r]; exact hrf, hdecl, ?_, ?_⟩
      · intro herr
        have hne : CatalogAllocOutcome.ofCheck ((catalogIdentityOf m s_com).bind (fun _ => declaredOf decl)) ≠ .ok := by
          cases h : (catalogIdentityOf m s_com).bind (fun _ => declaredOf decl) with
          | ok u => cases u; exact absurd h herr
          | error e => simp [CatalogAllocOutcome.ofCheck]
        exact ⟨hdeclErr herr, phaseErr _ hne⟩
      · intro hok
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
        refine ⟨hhdrEq, a, sw, rw_, d, ha, hsw, hrw, hd, ?_, ?_⟩
        · intro herr
          have hne : CatalogAllocOutcome.ofCheck (catalogCheckOf fields.type_code.val d) ≠ .ok := by
            cases h : catalogCheckOf fields.type_code.val d with
            | ok u => cases u; exact absurd h herr
            | error e => simp [CatalogAllocOutcome.ofCheck]
          exact ⟨hdErr herr, phaseErr _ hne⟩
        · intro hok2
          obtain ⟨-, -, -, -, rs, tl, hrs, htl, hrtF, hrtT⟩ := hdOk hok2
          refine ⟨rs, tl, by rw [hpfxEq r]; exact hrs, htl,
            fun hrf' => ⟨hrtF hrf', phaseErr (.checkErr (.malformed .tail)) (by simp)⟩,
            fun hrt' => ?_⟩
          intro global extra grid perm width hgl hex hgr hpm hwd
          rw [hhdrEq r] at hgl hex hgr hpm
          obtain ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq⟩ :=
            hrtT hrt' global extra grid perm width hgl hex hgr hpm hwd
          obtain ⟨wEnd, hwEnd, hEnd⟩ :=
            phaseConst (decide (catalogCheckOf fields.type_code.val ac = .ok ()))
          refine ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq, wEnd, hwEnd, fun redEnd hredEnd => ?_⟩
          obtain ⟨endOk, hendOk, hendEq⟩ := hEnd redEnd hredEnd
          refine ⟨endOk, hendOk, hendEq, ?_⟩
          rw [hendEq, ← hceq]
          cases catalogCheckOf fields.type_code.val ac <;> rfl

/-! ## 4. `V1File.catalog` heap-allocation failure refinement (`alloc-failure`, Row 3) -/

/-- **`HeaderDecisions.V1File.catalog`** heap-allocation failure refinement (`domain=alloc-failure`):
Models ALL preceding agreements AND ALL FOUR `try_reserve_exact` heap-allocation gates in
`catalog::read_mpi_catalog` strictly in Rust execution order — never binding decoded slices
(`global, extra, grid, perm`) or array checks before the four `read_vec` reservations succeed,
and never binding `allocProv` before `validate_catalog_arrays` returns `Ok(())`:
1. `MPI_File_get_size` agreement, 3-way `v1_catalog_size` (including the explicit 32-bit mixed
   conversion split), `agree_bytes` on `file_size.to_le_bytes()`, and `v1_prefix_in_file`.
2. **Gate 1 (`read_at(0, 96)` `reserve_agreed_with`)**: if any rank fails 96B reservation, every
   rank returns `CollectivePrecondition("catalog metadata allocation")` and agrees `false`.
3. Prefix read agreement + `bcast 0`, `v1_header_len` (identity → declared length).
4. **Gate 2 (`read_at(0, hl)` `reserve_agreed_with`)**: if any rank fails `hl` reservation, every
   rank returns `CollectivePrecondition("catalog metadata allocation")` and agrees `false`.
5. Full header read agreement + `bcast 0`, `decode_inner` prefix check + `check_v1_reserved` +
   `check_payload_tail`.
6. **Gate 3 (`decode_inner` four `read_vec` reservations)**: evaluated BEFORE `global/extra/grid/perm`
   slices exist. If rank `r` fails any of the four reservations, rank `r` exits directly to
   `with_catalog_file`'s closing agreement (`endOk = false`) with `AllocationFailed { requested }`
   (`count * 8`).
7. Only when rank `r` succeeds all four `read_vec` reservations are `global/extra/grid/perm`
   slices bound and checked via `validate_catalog_arrays`: if `catRes = .error err`, rank `r`
   never reaches provenance allocation and returns `.checkErr err`; if `catRes = .ok ()`, **Gate 4
   (`provenance` reservation)** runs, and `with_catalog_file`'s closing agreement yields
   `.allocFailed ((grid_rank + n) * 8)` on failing ranks, `.ok` when all ranks succeeded all five
   allocations, and `.resultValidationPrecondition` on locally-ok peers when another rank failed. -/
theorem catalog_alloc_failure_final (sem : MpiSemantics k) (native : Fin k → Std.I64)
    (hnat : ∀ s, 0 ≤ (native s).val) (r : Fin k) :
    -- Stage 1: MPI_File_get_size agreement (succeeded on all ranks; native-read-failure is sibling row)
    ∃ wGetSz : Fin k → Std.I32,
      (∀ s, phase_word true = ok (wGetSz s)) ∧
      ∀ redGetSz : Std.I32,
        [redGetSz.val] = sem.allreduceMin (fun s => [(wGetSz s).val]) r →
        ∃ getSzOk, phase_passed redGetSz = ok getSzOk ∧ getSzOk = true ∧
        -- Stage 2: v1_catalog_size per rank (3 exhaustive cases)
        ∃ szOpt : Fin k → Option Std.Usize,
          (∀ s, v1_catalog_size (native s) = ok (szOpt s)) ∧
          (((∃ s, szOpt s = none) ∧ (∃ t, (szOpt t).isSome)) →
            Usize.max < 2 ^ 63 - 1 ∧
            (∃ s, Usize.max < (native s).val.toNat ∧
              ∀ (pfx : Array Std.U8 96#usize) G E GR P,
                (v1FileOf pfx (native s).val.toNat G E GR P).catalog = .error (.malformed .size)) ∧
            (∃ t, (native t).val.toNat ≤ Usize.max) ∧
            (∃ s t, (native s).val ≠ (native t).val)) ∧
          ∀ sz : Fin k → Std.Usize, (∀ s, szOpt s = some (sz s)) →
            -- Stage 3: agree_bytes(c, &file_size.to_le_bytes())
            ∀ (lenSlice : Fin k → Slice Std.U64),
              (∀ s, wireU64 (lenSlice s) = [8]) →
              ∀ (minL maxL : Slice Std.U64),
                wireU64 minL = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                wireU64 maxL = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                ∀ (szBytes : Fin k → Slice Std.U8),
                  (∀ s, toBytes (szBytes s) = le64 (sz s).val) →
                  ∀ (minC maxC : Slice Std.U8),
                    wireU8 minC = sem.allreduceMin (fun s => wireU8 (szBytes s)) r →
                    wireU8 maxC = sem.allreduceMax (fun s => wireU8 (szBytes s)) r →
                    values_equal_u64 minL maxL = ok true ∧
                    ∃ chunks : Std.Usize, agreement_chunk_count 8#usize = ok chunks ∧ chunks.val = 1 ∧
                    ∃ stop : Std.Usize, agreement_chunk_bounds 8#usize 0#usize = ok (0#usize, stop) ∧ stop.val = 8 ∧
                    ∃ eq8 : Bool, bytes_equal_u8 minC maxC = ok eq8 ∧
                      (eq8 = true ↔ ∀ s, sz s = sz r) ∧
                      (eq8 = true →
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
                                    -- Gate 1 passed -> prefix read agreement + bcast 0 + v1_header_len
                                    (apOk = true →
                                      ∃ wRP : Fin k → Std.I32,
                                        (∀ s, phase_word true = ok (wRP s)) ∧
                                        ∀ redRP : Std.I32,
                                          [redRP.val] = sem.allreduceMin (fun s => [(wRP s).val]) r →
                                          ∃ rpOk, phase_passed redRP = ok rpOk ∧ rpOk = true ∧
                                          ∀ (pfxIn pfxOut : Fin k → Array Std.U8 96#usize),
                                            (∀ s, wireU8 (pfxOut s).to_slice =
                                              sem.bcast 0 (fun t => wireU8 (pfxIn t).to_slice) s) →
                                            ∃ fields m w s_com decl,
                                              check_v1_magic_and_version (pfxOut r) = ok m ∧
                                              read_v1_commit_word (pfxOut r) = ok w ∧
                                              SchemaKernel.commit_state w = ok s_com ∧
                                              read_v1_prefix_fields (pfxOut r) = ok fields ∧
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
                                                          -- Gate 2 failure
                                                          (ahOk = false →
                                                            (∃ s, allocHeader s = false) ∧
                                                            ∃ wEnd : Fin k → Std.I32,
                                                              (∀ s, phase_word false = ok (wEnd s)) ∧
                                                              ∀ redEnd : Std.I32,
                                                                [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                                ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                                                finishCatalogResult (fun _ => .allocMetaPrecondition) endOk r =
                                                                  .allocMetaPrecondition) ∧
                                                          -- Gate 2 passed -> full header read agreement + bcast 0 + decode_v1_catalog
                                                          (ahOk = true →
                                                            ∃ wRH : Fin k → Std.I32,
                                                              (∀ s, phase_word true = ok (wRH s)) ∧
                                                              ∀ redRH : Std.I32,
                                                                [redRH.val] = sem.allreduceMin (fun s => [(wRH s).val]) r →
                                                                ∃ rhOk, phase_passed redRH = ok rhOk ∧ rhOk = true ∧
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
                                                                          -- Allocation gate 3: four read_vec reservations BEFORE slices/arrays exist!
                                                                          ∀ allocG allocE allocGr allocP : Fin k → Bool,
                                                                            -- Branch 3a: rank r failed a read_vec reservation -> never reaches array checks or provenance
                                                                            (∀ err : CatalogAllocOutcome,
                                                                              readVecAllocFailure fields.n.val fields.extra_rank.val fields.grid_rank.val
                                                                                (allocG r) (allocE r) (allocGr r) (allocP r) = some err →
                                                                              err = (if !allocG r then .allocFailed (fields.n.val * 8)
                                                                                else if !allocE r then .allocFailed (fields.extra_rank.val * 8)
                                                                                else if !allocGr r then .allocFailed (fields.grid_rank.val * 8)
                                                                                else .allocFailed (fields.n.val * 8)) ∧
                                                                              ∀ peerOk : Fin k → Bool, peerOk r = false →
                                                                                ∃ wEnd : Fin k → Std.I32,
                                                                                  (∀ s, phase_word (peerOk s) = ok (wEnd s)) ∧
                                                                                  ∀ redEnd : Std.I32,
                                                                                    [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                                                    ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                                                                    ∀ localOut : Fin k → CatalogAllocOutcome,
                                                                                      localOut r = err →
                                                                                      finishCatalogResult localOut endOk r = err) ∧
                                                                            -- Branch 3b: rank r succeeded all four read_vec reservations -> slices now exist
                                                                            (readVecAllocFailure fields.n.val fields.extra_rank.val fields.grid_rank.val
                                                                              (allocG r) (allocE r) (allocGr r) (allocP r) = none →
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
                                                                                  let catRes := (v1FileOf (pfxIn 0) (native r).val.toNat
                                                                                    (global.val.map (·.val)) (extra.val.map (·.val))
                                                                                    (grid.val.map (·.val)) (perm.val.map (·.val))).catalog
                                                                                  catalogCheckOf fields.type_code.val ac = catRes ∧
                                                                                  -- Branch 3b1: array validation failed -> never reaches provenance reservation
                                                                                  (∀ cerr, catRes = .error cerr →
                                                                                    ∀ peerOk : Fin k → Bool, peerOk r = false →
                                                                                      ∃ wEnd : Fin k → Std.I32,
                                                                                        (∀ s, phase_word (peerOk s) = ok (wEnd s)) ∧
                                                                                        ∀ redEnd : Std.I32,
                                                                                          [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                                                          ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                                                                          ∀ localOut : Fin k → CatalogAllocOutcome,
                                                                                            localOut r = .checkErr cerr →
                                                                                            finishCatalogResult localOut endOk r = .checkErr cerr) ∧
                                                                                  -- Branch 3b2: array validation succeeded -> Gate 4: provenance reservation + closing agree
                                                                                  (catRes = .ok () →
                                                                                    ∀ allocProv : Fin k → Bool,
                                                                                      let localOut : Fin k → CatalogAllocOutcome := fun s =>
                                                                                        match readVecAllocFailure fields.n.val fields.extra_rank.val
                                                                                            fields.grid_rank.val (allocG s) (allocE s) (allocGr s) (allocP s) with
                                                                                        | some err => err
                                                                                        | none =>
                                                                                          if !allocProv s then
                                                                                            .allocFailed ((fields.grid_rank.val + fields.n.val) * 8)
                                                                                          else .ok
                                                                                      ∃ wEnd : Fin k → Std.I32,
                                                                                        (∀ s, phase_word (decide (localOut s = .ok)) = ok (wEnd s)) ∧
                                                                                        ∀ redEnd : Std.I32,
                                                                                          [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                                                          ∃ endOk, phase_passed redEnd = ok endOk ∧
                                                                                            (endOk = true ↔
                                                                                              ∀ s, allocG s = true ∧ allocE s = true ∧
                                                                                                allocGr s = true ∧ allocP s = true ∧
                                                                                                allocProv s = true) ∧
                                                                                            finishCatalogResult localOut endOk r =
                                                                                              if !allocProv r then
                                                                                                .allocFailed ((fields.grid_rank.val + fields.n.val) * 8)
                                                                                              else if endOk then .ok
                                                                                              else .resultValidationPrecondition))))))))) := by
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
  have phaseFalseMeta : ∃ w : Fin k → Std.I32, (∀ s, phase_word false = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ okB = false ∧
          finishCatalogResult (fun _ => .allocMetaPrecondition) okB r = .allocMetaPrecondition := by
    obtain ⟨w, hw, hrest⟩ := phaseConst false
    refine ⟨w, hw, fun red hred => ?_⟩
    obtain ⟨okB, hokB, hf⟩ := hrest red hred
    exact ⟨okB, hokB, hf, rfl⟩
  obtain ⟨wGetSz, hwGetSz, hGetSz⟩ := phaseConst true
  refine ⟨wGetSz, hwGetSz, fun redGetSz hredGetSz => ?_⟩
  obtain ⟨getSzOk, hgetSzOk, hgetSzT⟩ := hGetSz redGetSz hredGetSz
  choose szOpt hszOpt _ using fun s => v1_catalog_size_eq (native s) (hnat s)
  refine ⟨getSzOk, hgetSzOk, hgetSzT, szOpt, hszOpt, ?_, ?_⟩
  · rintro ⟨hnone, hsome⟩
    exact v1_catalog_size_split_facts native hnat szOpt hszOpt hnone hsome
  · intro sz hszSome lenSlice hlenW minL maxL hminL hmaxL szBytes hszB minC maxC hminC hmaxC
    obtain ⟨h1, chunks, hchunks, hch1, stop, hcbEq, hspEq, eq8, heq8, heq8Iff⟩ :=
      catalog_agree_file_size sem sz r lenSlice hlenW minL maxL hminL hmaxL szBytes hszB minC maxC hminC hmaxC
    refine ⟨h1, chunks, hchunks, hch1, stop, hcbEq, hspEq, eq8, heq8, heq8Iff, fun heqT => ?_⟩
    obtain ⟨o, ho, -, hsome⟩ := catalog_local_final (native r) (hnat r)
    rw [hszOpt r, ok.injEq] at ho; subst ho
    obtain ⟨-, pin, hpin, -, hpinT⟩ := hsome (sz r) (hszSome r)
    refine ⟨pin, hpin, fun hpt allocPrefix => ?_⟩
    obtain ⟨wAP, hwAP, hAP⟩ := phase_step sem allocPrefix r
    refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
    obtain ⟨apOk, hapOk, hapIff⟩ := hAP redAP hredAP
    refine ⟨apOk, hapOk, hapIff, fun hapF => ?_, fun hapT => ?_⟩
    · refine ⟨?_, phaseFalseMeta⟩
      by_contra hno
      have hall : ∀ s, allocPrefix s = true := fun s =>
        Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
      have := hapIff.mpr hall; rw [hapF] at this; cases this
    · obtain ⟨wRP, hwRP, hRP⟩ := phaseConst true
      refine ⟨wRP, hwRP, fun redRP hredRP => ?_⟩
      obtain ⟨rpOk, hrpOk, hrpT⟩ := hRP redRP hredRP
      refine ⟨rpOk, hrpOk, hrpT, fun pfxIn pfxOut hbpfx => ?_⟩
      have hpfxEq := bcast_array96_eq sem 0 pfxIn pfxOut hbpfx
      obtain ⟨fields, m, w, s_com, decl, hrf, hm, hw, hs_com, hdecl, -, -, hdeclOk⟩ :=
        hpinT hpt (pfxIn 0)
      refine ⟨fields, m, w, s_com, decl,
        by rw [hpfxEq r]; exact hm, by rw [hpfxEq r]; exact hw, hs_com,
        by rw [hpfxEq r]; exact hrf, hdecl, fun hok => ?_⟩
      obtain ⟨hl, hhlEq, hhlVal, hhl96, hhlMax, hhlSz, hrestHdr⟩ := hdeclOk hok
      refine ⟨hl, hhlEq, hhlVal, hhl96, hhlMax, hhlSz, fun allocHeader => ?_⟩
      obtain ⟨wAH, hwAH, hAH⟩ := phase_step sem allocHeader r
      refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
      obtain ⟨ahOk, hahOk, hahIff⟩ := hAH redAH hredAH
      refine ⟨ahOk, hahOk, hahIff, fun hahF => ?_, fun hahT => ?_⟩
      · refine ⟨?_, phaseFalseMeta⟩
        by_contra hno
        have hall : ∀ s, allocHeader s = true := fun s =>
          Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
        have := hahIff.mpr hall; rw [hahF] at this; cases this
      · obtain ⟨wRH, hwRH, hRH⟩ := phaseConst true
        refine ⟨wRH, hwRH, fun redRH hredRH => ?_⟩
        obtain ⟨rhOk, hrhOk, hrhT⟩ := hRH redRH hredRH
        refine ⟨rhOk, hrhOk, hrhT, fun hdrIn hdrOut hhdrLen hhdrTake hbhdr => ?_⟩
        have hhdrEq := bcast_slice_val_eq sem 0 hl.val hdrIn hdrOut hhdrLen hbhdr
        obtain ⟨a, sw, rw_, d, ha, hsw, hrw, hd, -, hdOk⟩ :=
          hrestHdr (hdrIn 0).val (hhdrLen 0) hhdrTake
        refine ⟨a, sw, rw_, d, ha, hsw, hrw, hd, fun hok2 => ?_⟩
        obtain ⟨-, -, -, -, rs, tl, hrs, htl, -, hrtT⟩ := hdOk hok2
        refine ⟨rs, tl, by rw [hpfxEq r]; exact hrs, htl, fun hrt' allocG allocE allocGr allocP => ?_⟩
        refine ⟨?_, ?_⟩
        · intro err herr
          have herrEq : err = (if !allocG r then .allocFailed (fields.n.val * 8)
              else if !allocE r then .allocFailed (fields.extra_rank.val * 8)
              else if !allocGr r then .allocFailed (fields.grid_rank.val * 8)
              else .allocFailed (fields.n.val * 8)) := by
            unfold readVecAllocFailure at herr
            cases hG : allocG r <;> cases hE : allocE r <;> cases hGr : allocGr r <;>
              cases hP : allocP r <;> simp [hG, hE, hGr, hP] at herr <;> exact herr.symm
          have herrNe : err ≠ .ok := by
            rw [herrEq]; cases allocG r <;> cases allocE r <;> cases allocGr r <;> simp
          refine ⟨herrEq, fun peerOk hpeerF => ?_⟩
          obtain ⟨wEnd, hwEnd, hEnd⟩ := phase_step sem peerOk r
          refine ⟨wEnd, hwEnd, fun redEnd hredEnd => ?_⟩
          obtain ⟨endOk, hendOk, hendIff⟩ := hEnd redEnd hredEnd
          have hendF : endOk = false := Bool.eq_false_iff.mpr fun ht => by
            have := hendIff.mp ht r; rw [hpeerF] at this; cases this
          refine ⟨endOk, hendOk, hendF, fun localOut hloc => ?_⟩
          unfold finishCatalogResult; rw [hloc]
          cases err <;> simp at herrNe ⊢
        · intro hrvNone global extra grid perm width hgl hex hgr hpm hwd
          rw [hhdrEq r] at hgl hex hgr hpm
          obtain ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq⟩ :=
            hrtT hrt' global extra grid perm width hgl hex hgr hpm hwd
          refine ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq, ?_, ?_⟩
          · intro cerr _ peerOk hpeerF
            obtain ⟨wEnd, hwEnd, hEnd⟩ := phase_step sem peerOk r
            refine ⟨wEnd, hwEnd, fun redEnd hredEnd => ?_⟩
            obtain ⟨endOk, hendOk, hendIff⟩ := hEnd redEnd hredEnd
            have hendF : endOk = false := Bool.eq_false_iff.mpr fun ht => by
              have := hendIff.mp ht r; rw [hpeerF] at this; cases this
            refine ⟨endOk, hendOk, hendF, fun localOut hloc => ?_⟩
            unfold finishCatalogResult; rw [hloc]
          · intro _ allocProv
            dsimp only
            set localOut : Fin k → CatalogAllocOutcome := fun s =>
              match readVecAllocFailure fields.n.val fields.extra_rank.val
                  fields.grid_rank.val (allocG s) (allocE s) (allocGr s) (allocP s) with
              | some err => err
              | none =>
                if !allocProv s then .allocFailed ((fields.grid_rank.val + fields.n.val) * 8)
                else .ok
            obtain ⟨wEnd, hwEnd, hEnd⟩ := phase_step sem (fun s => decide (localOut s = .ok)) r
            refine ⟨wEnd, hwEnd, fun redEnd hredEnd => ?_⟩
            obtain ⟨endOk, hendOk, hendIff⟩ := hEnd redEnd hredEnd
            have hlocOkIff : ∀ s, localOut s = .ok ↔
                allocG s = true ∧ allocE s = true ∧ allocGr s = true ∧ allocP s = true ∧ allocProv s = true := by
              intro s
              dsimp only [localOut]
              cases hrv : readVecAllocFailure fields.n.val fields.extra_rank.val fields.grid_rank.val
                  (allocG s) (allocE s) (allocGr s) (allocP s) with
              | none =>
                have h4 := (readVecAllocFailure_eq_none_iff _ _ _ _ _ _ _).mp hrv
                cases hp' : allocProv s <;> simp [h4]
              | some err =>
                have hnot4 : ¬ (allocG s = true ∧ allocE s = true ∧ allocGr s = true ∧ allocP s = true) := fun h4 => by
                  rw [(readVecAllocFailure_eq_none_iff _ _ _ _ _ _ _).mpr h4] at hrv; cases hrv
                have herrNe : err ≠ .ok :=
                  readVecAllocFailure_some_ne_ok _ _ _ _ _ _ _ err hrv
                exact ⟨fun h => absurd h herrNe, fun h => absurd ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩ hnot4⟩
            refine ⟨endOk, hendOk, ?_, ?_⟩
            · rw [hendIff]
              exact ⟨fun hall s => (hlocOkIff s).mp (of_decide_eq_true (hall s)),
                fun hall s => decide_eq_true ((hlocOkIff s).mpr (hall s))⟩
            · unfold finishCatalogResult
              dsimp only [localOut]
              rw [hrvNone]
              cases allocProv r <;> cases endOk <;> rfl

/-! ## 5. `V1File.read` composed metadata protocol (`mpi_io::read_mpi_inner`, Row 6) -/

/-- Native/collective phase identifiers of `mpi_io::read_mpi_inner`'s metadata stages. -/
inductive V1ReadPhase where
  | fileSize
  | prefixRead
  | prefixBcast
  | headerAlloc
  | headerRead
  | headerBcast
  | headerMeta
  deriving DecidableEq

/-- Exact per-rank runtime outcome of `mpi_io::read_mpi_inner` from `agreed_u64_file_size` through
the `header metadata validation` agreement (`mpi_io.rs:596-661, 805-833, 1111-1154, 1325-1365`),
preserving every distinct per-rank error:
- `invalidFileSize` (`InvalidFile { reason: "file size" }`) vs peer `precondition .fileSize`
- `fileSizeDiffers` (`InvalidFile { reason: "file size differs between ranks" }`)
- `mpiBcast phase code` (`IoError::Mpi { operation, code }` on failing rank) vs peer `precondition phase`
- `allocFailed requested` (`IoError::AllocationFailed { requested }` on failing rank) vs peer `precondition`
- `checkErr e` (every `V1File.read` defect: `InvalidFile`, `IncompleteFile`, `UnsupportedScalar`, `MetadataMismatch`)
- `ok` (metadata accepted on all ranks; byte-subarray setup, payload read, physical staging,
  post-read cleanup, and destination publication follow this metadata-only stage). -/
inductive V1ReadMetaOutcome where
  | ok
  | checkErr (err : HeaderError)
  | invalidFileSize
  | fileSizeDiffers
  | mpiBcast (phase : V1ReadPhase) (code : ℤ)
  | allocFailed (requested : ℕ)
  | precondition (phase : V1ReadPhase)
  deriving DecidableEq

/-- Lift `HeaderDecisions.Check` (`V1File.read`) into `V1ReadMetaOutcome`. -/
def V1ReadMetaOutcome.ofCheck : Check → V1ReadMetaOutcome
  | .ok () => .ok
  | .error e => .checkErr e

/-- `agreed_u64_file_size` gate 1 (`mpi_io.rs:1330-1342`): failing rank returns
`InvalidFile("file size")`, ok peer returns `CollectivePrecondition("MPI-IO file size")`. -/
def v1ReadFileSizeResult (nativeSize : Fin k → Option Std.U64) (szOk : Bool) (r : Fin k) :
    V1ReadMetaOutcome :=
  if szOk then .ok
  else if (nativeSize r).isSome then .precondition .fileSize
  else .invalidFileSize

/-- `root_read_broadcast` checked broadcast (`mpi_io.rs:823-832`): runs `ffi::bcast_bytes` on the
duplicate communicator (`semDup`), agrees `sent.is_ok()` on the original communicator (`sem`),
returning `IoError::Mpi { operation, code }` on failing ranks and `CollectivePrecondition` on peers. -/
def v1ReadBcastResult (phase : V1ReadPhase) (bcastErr : Fin k → Option Std.I32) (bOk : Bool)
    (r : Fin k) : V1ReadMetaOutcome :=
  if bOk then .ok
  else match bcastErr r with
    | some code => .mpiBcast phase code.val
    | none => .precondition phase

/-- `reserve_agreed` (`mpi_io.rs:1111-1154`): failing rank returns `AllocationFailed { requested }`,
ok peer returns `CollectivePrecondition(phase)`. -/
def v1ReadAllocResult (phase : V1ReadPhase) (req : ℕ) (allocOk : Fin k → Bool) (aOk : Bool)
    (r : Fin k) : V1ReadMetaOutcome :=
  if aOk then .ok
  else if allocOk r then .precondition phase
  else .allocFailed req

/-- Local `read_vec` failure inside `Header::decode_inner` (`mpi_io.rs:1880-1897`), evaluated
BEFORE decoded slices or `validate_arrays`/`matches_view`/`check_payload_extent` exist. -/
def v1ReadVecAllocFailure (n er gr : ℕ) (allocG allocE allocGr allocP : Bool) :
    Option V1ReadMetaOutcome :=
  if !allocG then some (.allocFailed (n * 8))
  else if !allocE then some (.allocFailed (er * 8))
  else if !allocGr then some (.allocFailed (gr * 8))
  else if !allocP then some (.allocFailed (n * 8))
  else none

private lemma v1ReadVecAllocFailure_eq_none_iff (n er gr : ℕ) (aG aE aGr aP : Bool) :
    v1ReadVecAllocFailure n er gr aG aE aGr aP = none ↔
      aG = true ∧ aE = true ∧ aGr = true ∧ aP = true := by
  unfold v1ReadVecAllocFailure
  cases aG <;> cases aE <;> cases aGr <;> cases aP <;> simp

private lemma v1ReadVecAllocFailure_some_ne_ok (n er gr : ℕ) (aG aE aGr aP : Bool)
    (err : V1ReadMetaOutcome) (h : v1ReadVecAllocFailure n er gr aG aE aGr aP = some err) :
    err ≠ .ok := by
  unfold v1ReadVecAllocFailure at h
  cases aG <;> cases aE <;> cases aGr <;> cases aP <;> simp at h <;> subst h <;> simp

/-- `agree_local(..., "header metadata validation")` (`mpi_io.rs:644-659, 1347-1356`). -/
def agreeMetaResult (localRes : Fin k → V1ReadMetaOutcome) (mOk : Bool) (r : Fin k) :
    V1ReadMetaOutcome :=
  if mOk then .ok
  else match localRes r with
    | .ok => .precondition .headerMeta
    | err => err

/-- **`HeaderDecisions.V1File.read`** composed metadata protocol at `mpi_io::read_mpi_inner`
(`observation=composed`, `domain=all`):
Composes `V1HeaderRefinement.read_local_final` with `MpiSemantics` on BOTH the original
communicator `sem` (agreements) and the duplicate error-return communicator `semDup` (checked
broadcasts `MPI_Bcast`), producing one explicit per-rank `V1ReadMetaOutcome` at EVERY gate:
1. `agreed_u64_file_size`: `file_get_size` agreement (`invalidFileSize` on failing ranks,
   `precondition .fileSize` on ok peers), then `values_equal_u64` (`fileSizeDiffers` on all ranks
   when sizes disagree).
2. `v1_prefix_in_file`: `false` returns `V1ReadMetaOutcome.ofCheck (f.read v)` (`InvalidFile`).
3. `root_read_broadcast` (prefix): read agreement (`precondition .prefixRead` on all ranks on
   failure), then `bcast` on `semDup` bound to `agree_phase` on `sem` (`.mpiBcast .prefixBcast code`
   on failing rank, `.precondition .prefixBcast` on ok peers; `semDup.bcast` equality on success).
4. `agree_local` on `Header::parse_prefix(&prefix, false)`: error returns `ofCheck (f.read v)`.
5. `v1_header_in_file`: `false` returns `ofCheck (f.read v)`.
6. `reserve_agreed` (`header allocation`): failing rank returns `.allocFailed header_len`, ok peer
   returns `.precondition .headerAlloc`.
7. `root_read_broadcast` (full header): read agreement (`precondition .headerRead`), then `bcast`
   on `semDup` bound to `agree_phase` on `sem` (`.mpiBcast .headerBcast code` on failing rank,
   `.precondition .headerBcast` on ok peers; `semDup.bcast` equality on success).
8. `agree_local` (`header metadata validation`): `check_v1_reserved` FIRST (before any `read_vec`),
   then the four `read_vec` reservations BEFORE quantifying `global/extra/grid/perm` slices
   (failing rank returns `.allocFailed (count * 8)` without touching slices/arrays), then on ranks
   where all four reservations succeed, `validate_arrays`/`matches_view`/`check_payload_extent`
   and closing agreement yielding `ofCheck (f.read v)` when `f.read v` fails, `.ok` when all ranks
   succeed, or `.precondition .headerMeta` on locally-ok ranks when a peer failed `read_vec`.

Scope note: this theorem observes the metadata protocol through `header metadata validation`.
Byte-subarray setup, payload read, physical staging, post-read cleanup, and destination
publication follow downstream of this stage. -/
theorem read_composed_final (sem semDup : MpiSemantics k)
    (nativeSize : Fin k → Option Std.U64)
    (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize) (r : Fin k) :
    -- Stage 1a: agreed_u64_file_size -> agree_phase(comm, size.is_some(), "MPI-IO file size")
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word (nativeSize s).isSome = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szOk, phase_passed redSz = ok szOk ∧
          (szOk = true ↔ ∀ s, (nativeSize s).isSome = true) ∧
          -- Stage 1a failure: exact per-rank outcome
          (szOk = false →
            (∃ s, nativeSize s = none) ∧
            (nativeSize r = none → v1ReadFileSizeResult nativeSize szOk r = .invalidFileSize) ∧
            (∀ v, nativeSize r = some v → v1ReadFileSizeResult nativeSize szOk r = .precondition .fileSize)) ∧
          -- Stage 1b: agree_file_size_value -> values_equal_u64
          (szOk = true →
            ∀ fs : Fin k → Std.U64, (∀ s, nativeSize s = some (fs s)) →
              ∀ fsSlice : Fin k → Slice Std.U64,
                (∀ s, wireU64 (fsSlice s) = [((fs s).val : ℤ)]) →
                ∀ minFs maxFs : Slice Std.U64,
                  wireU64 minFs = sem.allreduceMin (fun s => wireU64 (fsSlice s)) r →
                  wireU64 maxFs = sem.allreduceMax (fun s => wireU64 (fsSlice s)) r →
                  ∃ fsEq, values_equal_u64 minFs maxFs = ok fsEq ∧
                    (fsEq = true ↔ ∀ s, fs s = fs r) ∧
                    -- Stage 1b failure: file size differs between ranks on every rank
                    (fsEq = false →
                      (∃ s t, fs s ≠ fs t) ∧
                      (if fsEq then V1ReadMetaOutcome.ok else .fileSizeDiffers) = .fileSizeDiffers) ∧
                    -- Stage 2: v1_prefix_in_file
                    (fsEq = true →
                      ∃ pin, v1_prefix_in_file (fs r) = ok pin ∧
                        (pin = false →
                          ∀ (pfx : Array Std.U8 96#usize) G E GR P,
                            V1ReadMetaOutcome.ofCheck
                              ((v1FileOf pfx (fs r).val G E GR P).read
                                ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩) =
                              .checkErr (.failed .invalidFile)) ∧
                        -- Stage 3: root_read_broadcast (prefix read on sem, checked bcast on semDup + agree on sem)
                        (pin = true →
                          ∀ pfxReadOk : Fin k → Bool,
                            ∃ wPR : Fin k → Std.I32,
                              (∀ s, phase_word (pfxReadOk s) = ok (wPR s)) ∧
                              ∀ redPR : Std.I32,
                                [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                                ∃ prOk, phase_passed redPR = ok prOk ∧
                                  (prOk = true ↔ ∀ s, pfxReadOk s = true) ∧
                                  -- Stage 3a failure: prefix native read failed -> CollectivePrecondition on every rank
                                  (prOk = false →
                                    (∃ s, pfxReadOk s = false) ∧
                                    (if prOk then V1ReadMetaOutcome.ok else .precondition .prefixRead) =
                                      .precondition .prefixRead) ∧
                                  -- Stage 3b: checked bcast on dup_raw (semDup) + agree_phase on comm (sem)
                                  (prOk = true →
                                    ∀ pfxBcastErr : Fin k → Option Std.I32,
                                      ∃ wPB : Fin k → Std.I32,
                                        (∀ s, phase_word (pfxBcastErr s).isNone = ok (wPB s)) ∧
                                        ∀ redPB : Std.I32,
                                          [redPB.val] = sem.allreduceMin (fun s => [(wPB s).val]) r →
                                          ∃ pbOk, phase_passed redPB = ok pbOk ∧
                                            (pbOk = true ↔ ∀ s, pfxBcastErr s = none) ∧
                                            -- Stage 3b failure: exact MPI_Bcast code on failing rank, precondition on peers
                                            (pbOk = false →
                                              (∃ s, (pfxBcastErr s).isSome) ∧
                                              (∀ code, pfxBcastErr r = some code →
                                                v1ReadBcastResult .prefixBcast pfxBcastErr pbOk r =
                                                  .mpiBcast .prefixBcast code.val) ∧
                                              (pfxBcastErr r = none →
                                                v1ReadBcastResult .prefixBcast pfxBcastErr pbOk r =
                                                  .precondition .prefixBcast)) ∧
                                            -- Stage 3b passed: semDup.bcast delivers identical prefix -> Stage 4: parse_prefix
                                            (pbOk = true →
                                              ∀ (pfxIn pfxOut : Fin k → Array Std.U8 96#usize),
                                                (∀ s, wireU8 (pfxOut s).to_slice =
                                                  semDup.bcast 0 (fun t => wireU8 (pfxIn t).to_slice) s) →
                                                (∀ s, pfxOut s = pfxIn 0) ∧
                                                ∃ fields m w s_com a sw rw d,
                                                  read_v1_prefix_fields (pfxOut r) = ok fields ∧
                                                  check_v1_magic_and_version (pfxOut r) = ok m ∧
                                                  read_v1_commit_word (pfxOut r) = ok w ∧
                                                  SchemaKernel.commit_state w = ok s_com ∧
                                                  SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
                                                  ScalarCodeKernel.scalar_width fields.type_code = ok sw ∧
                                                  FormatKernel.retired_scalar_width fields.type_code = ok rw ∧
                                                  v1_prefix_check fields a (widthU64 sw) (widthU64 rw) false = ok d ∧
                                                  let parseRes := (identityOf m s_com).bind (fun _ => checkOf fields.type_code.val d)
                                                  ∃ wPP : Fin k → Std.I32,
                                                    (∀ s, phase_word (decide (parseRes = .ok ())) = ok (wPP s)) ∧
                                                    ∀ redPP : Std.I32,
                                                      [redPP.val] = sem.allreduceMin (fun s => [(wPP s).val]) r →
                                                      ∃ ppOk, phase_passed redPP = ok ppOk ∧
                                                        ppOk = decide (parseRes = .ok ()) ∧
                                                        (ppOk = false →
                                                          ∀ G E GR P,
                                                            V1ReadMetaOutcome.ofCheck
                                                              ((v1FileOf (pfxIn 0) (fs r).val G E GR P).read
                                                                ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩) =
                                                              V1ReadMetaOutcome.ofCheck parseRes) ∧
                                                        -- Stage 5: v1_header_in_file
                                                        (ppOk = true →
                                                          96 ≤ fields.header_len.val ∧ fields.header_len.val ≤ 1024 * 1024 ∧
                                                          fields.header_len.val ≤ Usize.max ∧
                                                          ∃ hi, v1_header_in_file fields.header_len (fs r) = ok hi ∧
                                                            (hi = false →
                                                              ∀ G E GR P,
                                                                V1ReadMetaOutcome.ofCheck
                                                                  ((v1FileOf (pfxIn 0) (fs r).val G E GR P).read
                                                                    ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩) =
                                                                  .checkErr (.failed .invalidFile)) ∧
                                                            -- Stage 6: reserve_agreed(..., "header allocation")
                                                            (hi = true →
                                                              ∀ allocHdrOk : Fin k → Bool,
                                                                ∃ wAH : Fin k → Std.I32,
                                                                  (∀ s, phase_word (allocHdrOk s) = ok (wAH s)) ∧
                                                                  ∀ redAH : Std.I32,
                                                                    [redAH.val] = sem.allreduceMin (fun s => [(wAH s).val]) r →
                                                                    ∃ ahOk, phase_passed redAH = ok ahOk ∧
                                                                      (ahOk = true ↔ ∀ s, allocHdrOk s = true) ∧
                                                                      -- Stage 6 failure: exact per-rank AllocationFailed vs CollectivePrecondition
                                                                      (ahOk = false →
                                                                        (∃ s, allocHdrOk s = false) ∧
                                                                        (allocHdrOk r = false →
                                                                          v1ReadAllocResult .headerAlloc fields.header_len.val allocHdrOk ahOk r =
                                                                            .allocFailed fields.header_len.val) ∧
                                                                        (allocHdrOk r = true →
                                                                          v1ReadAllocResult .headerAlloc fields.header_len.val allocHdrOk ahOk r =
                                                                            .precondition .headerAlloc)) ∧
                                                                      -- Stage 7: root_read_broadcast (full header read on sem, checked bcast on semDup + agree on sem)
                                                                      (ahOk = true →
                                                                        ∀ hdrReadOk : Fin k → Bool,
                                                                          ∃ wHR : Fin k → Std.I32,
                                                                            (∀ s, phase_word (hdrReadOk s) = ok (wHR s)) ∧
                                                                            ∀ redHR : Std.I32,
                                                                              [redHR.val] = sem.allreduceMin (fun s => [(wHR s).val]) r →
                                                                              ∃ hrOk, phase_passed redHR = ok hrOk ∧
                                                                                (hrOk = true ↔ ∀ s, hdrReadOk s = true) ∧
                                                                                -- Stage 7a failure
                                                                                (hrOk = false →
                                                                                  (∃ s, hdrReadOk s = false) ∧
                                                                                  (if hrOk then V1ReadMetaOutcome.ok else .precondition .headerRead) =
                                                                                    .precondition .headerRead) ∧
                                                                                -- Stage 7b: checked full-header bcast on semDup + agree on sem
                                                                                (hrOk = true →
                                                                                  ∀ hdrBcastErr : Fin k → Option Std.I32,
                                                                                    ∃ wHB : Fin k → Std.I32,
                                                                                      (∀ s, phase_word (hdrBcastErr s).isNone = ok (wHB s)) ∧
                                                                                      ∀ redHB : Std.I32,
                                                                                        [redHB.val] = sem.allreduceMin (fun s => [(wHB s).val]) r →
                                                                                        ∃ hbOk, phase_passed redHB = ok hbOk ∧
                                                                                          (hbOk = true ↔ ∀ s, hdrBcastErr s = none) ∧
                                                                                          -- Stage 7b failure: exact MPI_Bcast code on failing rank, precondition on peers
                                                                                          (hbOk = false →
                                                                                            (∃ s, (hdrBcastErr s).isSome) ∧
                                                                                            (∀ code, hdrBcastErr r = some code →
                                                                                              v1ReadBcastResult .headerBcast hdrBcastErr hbOk r =
                                                                                                .mpiBcast .headerBcast code.val) ∧
                                                                                            (hdrBcastErr r = none →
                                                                                              v1ReadBcastResult .headerBcast hdrBcastErr hbOk r =
                                                                                                .precondition .headerBcast)) ∧
                                                                                          -- Stage 7b passed: semDup.bcast delivers full header -> Stage 8: header metadata validation
                                                                                          (hbOk = true →
                                                                                            ∀ (hdrIn hdrOut : Fin k → Slice Std.U8),
                                                                                              (∀ s, (hdrIn s).length = fields.header_len.val) →
                                                                                              (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                                                                              (∀ s, wireU8 (hdrOut s) =
                                                                                                semDup.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                                                                              (∀ s, (hdrOut s).val = (hdrIn 0).val) ∧
                                                                                              ∃ res, check_v1_reserved (pfxOut r) = ok res ∧
                                                                                                -- Stage 8a: reserved field check BEFORE any read_vec reservation
                                                                                                (res = false →
                                                                                                  (∀ G E GR P,
                                                                                                    V1ReadMetaOutcome.ofCheck
                                                                                                      ((v1FileOf (pfxIn 0) (fs r).val G E GR P).read
                                                                                                        ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩) =
                                                                                                      .checkErr (.failed .invalidFile)) ∧
                                                                                                  ∃ wM : Fin k → Std.I32,
                                                                                                    (∀ s, phase_word false = ok (wM s)) ∧
                                                                                                    ∀ redM : Std.I32,
                                                                                                      [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
                                                                                                      ∃ mOk, phase_passed redM = ok mOk ∧ mOk = false ∧
                                                                                                      agreeMetaResult (fun _ => .checkErr (.failed .invalidFile)) mOk r =
                                                                                                        .checkErr (.failed .invalidFile)) ∧
                                                                                                -- Stage 8b: four read_vec reservations BEFORE slices/arrays exist!
                                                                                                (res = true →
                                                                                                  ∀ allocG allocE allocGr allocP : Fin k → Bool,
                                                                                                    -- Branch 8b1: rank r failed read_vec -> no slices created, exact AllocationFailed
                                                                                                    (∀ err : V1ReadMetaOutcome,
                                                                                                      v1ReadVecAllocFailure fields.n.val fields.extra_rank.val fields.grid_rank.val
                                                                                                        (allocG r) (allocE r) (allocGr r) (allocP r) = some err →
                                                                                                      err = (if !allocG r then .allocFailed (fields.n.val * 8)
                                                                                                        else if !allocE r then .allocFailed (fields.extra_rank.val * 8)
                                                                                                        else if !allocGr r then .allocFailed (fields.grid_rank.val * 8)
                                                                                                        else .allocFailed (fields.n.val * 8)) ∧
                                                                                                      ∀ peerOk : Fin k → Bool, peerOk r = false →
                                                                                                        ∃ wM : Fin k → Std.I32,
                                                                                                          (∀ s, phase_word (peerOk s) = ok (wM s)) ∧
                                                                                                          ∀ redM : Std.I32,
                                                                                                            [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
                                                                                                            ∃ mOk, phase_passed redM = ok mOk ∧ mOk = false ∧
                                                                                                            ∀ localRes : Fin k → V1ReadMetaOutcome,
                                                                                                              localRes r = err →
                                                                                                              agreeMetaResult localRes mOk r = err) ∧
                                                                                                    -- Branch 8b2: rank r succeeded all four read_vec reservations -> slices now exist
                                                                                                    (v1ReadVecAllocFailure fields.n.val fields.extra_rank.val fields.grid_rank.val
                                                                                                      (allocG r) (allocE r) (allocGr r) (allocP r) = none →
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
                                                                                                        let f := v1FileOf (pfxIn 0) (fs r).val (global.val.map (·.val))
                                                                                                          (extra.val.map (·.val)) (grid.val.map (·.val)) (perm.val.map (·.val))
                                                                                                        let v : Requested := ⟨vglobal.val.map (·.val), vextra.val.map (·.val),
                                                                                                          vcode.val, vwidth.val⟩
                                                                                                        ∃ sh g p e ar,
                                                                                                          FormatKernel.valid_shape global = ok sh ∧
                                                                                                          SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
                                                                                                          FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
                                                                                                          FormatKernel.element_count_u64_two global extra = ok e ∧
                                                                                                          v1_arrays_check sh (sh && isOk g) (sh && isOk g && p)
                                                                                                            (if sh && isOk g && p then e else none)
                                                                                                            (UScalar.cast .U64 width) fields.payload_bytes = ok ar ∧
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
                                                                                                                ∃ tl, check_payload_tail fields.payload_offset
                                                                                                                  fields.payload_bytes (fs r) = ok tl ∧
                                                                                                                  f.read v = require tl (.failed .invalidFile))) ∧
                                                                                                          -- Closing agree_local over read_vec + f.read v (UNCONDITIONAL on peer allocs!)
                                                                                                          let localRes : Fin k → V1ReadMetaOutcome := fun s =>
                                                                                                            match v1ReadVecAllocFailure fields.n.val fields.extra_rank.val
                                                                                                                fields.grid_rank.val (allocG s) (allocE s) (allocGr s) (allocP s) with
                                                                                                            | some err => err
                                                                                                            | none => V1ReadMetaOutcome.ofCheck (f.read v)
                                                                                                          ∃ wM : Fin k → Std.I32,
                                                                                                            (∀ s, phase_word (decide (localRes s = .ok)) = ok (wM s)) ∧
                                                                                                            ∀ redM : Std.I32,
                                                                                                              [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
                                                                                                              ∃ mOk, phase_passed redM = ok mOk ∧
                                                                                                                (mOk = true ↔
                                                                                                                  f.read v = .ok () ∧
                                                                                                                  ∀ s, allocG s = true ∧ allocE s = true ∧
                                                                                                                    allocGr s = true ∧ allocP s = true) ∧
                                                                                                                agreeMetaResult localRes mOk r =
                                                                                                                  match f.read v with
                                                                                                                  | .error err => .checkErr err
                                                                                                                  | .ok () => if mOk then .ok else .precondition .headerMeta)))))))))))) := by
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
  · intro hszF
    refine ⟨?_, ?_, ?_⟩
    · by_contra hno
      have hall : ∀ s, (nativeSize s).isSome = true := fun s =>
        Option.isSome_iff_ne_none.mpr fun hn => hno ⟨s, hn⟩
      have := hszIff.mpr hall; rw [hszF] at this; cases this
    · intro hr; simp [v1ReadFileSizeResult, hszF, hr]
    · intro v hr; simp [v1ReadFileSizeResult, hszF, hr]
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
    refine ⟨_, hveq, ?_, ?_, ?_⟩
    · rw [decide_eq_true_eq, Agreement.valuesEqual_iff]
      constructor
      · intro h s
        exact UScalar.eq_of_val_eq (congrFun (h s r) 0)
      · intro h s t; funext _; rw [h s, h t]
    · intro hfsF
      refine ⟨?_, by simp [hfsF]⟩
      by_contra hno
      push Not at hno
      have hveqT : Agreement.valuesEqual (fun s (_ : Fin 1) => (fs s).val) :=
        (Agreement.valuesEqual_iff _).mpr fun s t => by funext _; rw [hno s t]
      exact absurd (decide_eq_true hveqT) (by rw [hfsF]; decide)
    · intro hfsEq
      obtain ⟨pin, hpin, hpinF, hpinT⟩ := read_local_final (fs r) vglobal vextra vcode vwidth
      refine ⟨pin, hpin, fun hpf pfx G E GR P => by rw [hpinF hpf]; rfl, fun hpt pfxReadOk => ?_⟩
      obtain ⟨wPR, hwPR, hPR⟩ := phase_step sem pfxReadOk r
      refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
      obtain ⟨prOk, hprOk, hprIff⟩ := hPR redPR hredPR
      refine ⟨prOk, hprOk, hprIff, ?_, ?_⟩
      · intro hprF
        refine ⟨?_, by simp [hprF]⟩
        by_contra hno
        have hall : ∀ s, pfxReadOk s = true := fun s =>
          Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
        have := hprIff.mpr hall; rw [hprF] at this; cases this
      · intro _ pfxBcastErr
        obtain ⟨wPB, hwPB, hPB⟩ := phase_step sem (fun s => (pfxBcastErr s).isNone) r
        refine ⟨wPB, hwPB, fun redPB hredPB => ?_⟩
        obtain ⟨pbOk, hpbOk, hpbIff⟩ := hPB redPB hredPB
        have hpbIff' : pbOk = true ↔ ∀ s, pfxBcastErr s = none := by
          rw [hpbIff]; exact ⟨fun h s => Option.isNone_iff_eq_none.mp (h s),
            fun h s => Option.isNone_iff_eq_none.mpr (h s)⟩
        refine ⟨pbOk, hpbOk, hpbIff', ?_, ?_⟩
        · intro hpbF
          refine ⟨?_, ?_, ?_⟩
          · by_contra hno
            have hall : ∀ s, pfxBcastErr s = none := fun s =>
              Option.not_isSome_iff_eq_none.mp fun hs => hno ⟨s, hs⟩
            have := hpbIff'.mpr hall; rw [hpbF] at this; cases this
          · intro code hrc; simp [v1ReadBcastResult, hpbF, hrc]
          · intro hrn; simp [v1ReadBcastResult, hpbF, hrn]
        · intro _ pfxIn pfxOut hbpfx
          have hpfxEq := bcast_array96_eq semDup 0 pfxIn pfxOut hbpfx
          obtain ⟨fields, m, w, s_com, a, sw, rw_, d, hrf, hm, hw, hs_com, ha, hsw, hrw, hd,
            hparseErr, hparseOk⟩ := hpinT hpt (pfxIn 0)
          set parseRes := (identityOf m s_com).bind (fun _ => checkOf fields.type_code.val d)
          obtain ⟨wPP, hwPP, hPP⟩ := phaseConst (decide (parseRes = .ok ()))
          refine ⟨hpfxEq, fields, m, w, s_com, a, sw, rw_, d, by rw [hpfxEq r]; exact hrf,
            by rw [hpfxEq r]; exact hm, by rw [hpfxEq r]; exact hw, hs_com, ha, hsw, hrw, hd,
            wPP, hwPP, fun redPP hredPP => ?_⟩
          obtain ⟨ppOk, hppOk, hppEq⟩ := hPP redPP hredPP
          refine ⟨ppOk, hppOk, hppEq, fun hppF G E GR P => ?_, fun hppT => ?_⟩
          · rw [hparseErr (by rw [hppF] at hppEq; exact of_decide_eq_false hppEq.symm)]
          · have hpok : parseRes = .ok () := by
              rw [hppT] at hppEq; exact of_decide_eq_true hppEq.symm
            obtain ⟨h96, hmax, -, -, -, -, -, hi, hhi, hhiF, hhiT⟩ := hparseOk hpok
            have hlenUsize : fields.header_len.val ≤ Usize.max := by
              have := usize_max_ge; omega
            refine ⟨h96, hmax, hlenUsize, hi, hhi, fun hhif G E GR P => by rw [hhiF hhif]; rfl,
              fun hhiOk allocHdrOk => ?_⟩
            obtain ⟨wAH, hwAH, hAH⟩ := phase_step sem allocHdrOk r
            refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
            obtain ⟨ahOk, hahOk, hahIff⟩ := hAH redAH hredAH
            refine ⟨ahOk, hahOk, hahIff, ?_, ?_⟩
            · intro hahF
              refine ⟨?_, ?_, ?_⟩
              · by_contra hno
                have hall : ∀ s, allocHdrOk s = true := fun s =>
                  Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
                have := hahIff.mpr hall; rw [hahF] at this; cases this
              · intro hrf'; simp [v1ReadAllocResult, hahF, hrf']
              · intro hrt'; simp [v1ReadAllocResult, hahF, hrt']
            · intro _ hdrReadOk
              obtain ⟨wHR, hwHR, hHR⟩ := phase_step sem hdrReadOk r
              refine ⟨wHR, hwHR, fun redHR hredHR => ?_⟩
              obtain ⟨hrOk, hhrOk, hhrIff⟩ := hHR redHR hredHR
              refine ⟨hrOk, hhrOk, hhrIff, ?_, ?_⟩
              · intro hhrF
                refine ⟨?_, by simp [hhrF]⟩
                by_contra hno
                have hall : ∀ s, hdrReadOk s = true := fun s =>
                  Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
                have := hhrIff.mpr hall; rw [hhrF] at this; cases this
              · intro _ hdrBcastErr
                obtain ⟨wHB, hwHB, hHB⟩ := phase_step sem (fun s => (hdrBcastErr s).isNone) r
                refine ⟨wHB, hwHB, fun redHB hredHB => ?_⟩
                obtain ⟨hbOk, hhbOk, hhbIff⟩ := hHB redHB hredHB
                have hhbIff' : hbOk = true ↔ ∀ s, hdrBcastErr s = none := by
                  rw [hhbIff]; exact ⟨fun h s => Option.isNone_iff_eq_none.mp (h s),
                    fun h s => Option.isNone_iff_eq_none.mpr (h s)⟩
                refine ⟨hbOk, hhbOk, hhbIff', ?_, ?_⟩
                · intro hhbF
                  refine ⟨?_, ?_, ?_⟩
                  · by_contra hno
                    have hall : ∀ s, hdrBcastErr s = none := fun s =>
                      Option.not_isSome_iff_eq_none.mp fun hs => hno ⟨s, hs⟩
                    have := hhbIff'.mpr hall; rw [hhbF] at this; cases this
                  · intro code hrc; simp [v1ReadBcastResult, hhbF, hrc]
                  · intro hrn; simp [v1ReadBcastResult, hhbF, hrn]
                · intro _ hdrIn hdrOut hhdrLen hhdrTake hbhdr
                  have hhdrEq := bcast_slice_val_eq semDup 0 fields.header_len.val hdrIn hdrOut hhdrLen hbhdr
                  obtain ⟨res, hres, hresF, hresT⟩ := hhiT hhiOk (hdrIn 0).val (hhdrLen 0) hhdrTake
                  refine ⟨hhdrEq, res, by rw [hpfxEq r]; exact hres, ?_, ?_⟩
                  · intro hrf'
                    obtain ⟨wM, hwM, hM⟩ := phaseConst false
                    refine ⟨fun G E GR P => by rw [hresF hrf']; rfl, wM, hwM, fun redM hredM => ?_⟩
                    obtain ⟨mOk, hmOk, hmF⟩ := hM redM hredM
                    exact ⟨mOk, hmOk, hmF, by simp [agreeMetaResult, hmF]⟩
                  · intro hrt' allocG allocE allocGr allocP
                    refine ⟨?_, ?_⟩
                    · intro err herr
                      have herrEq : err = (if !allocG r then .allocFailed (fields.n.val * 8)
                          else if !allocE r then .allocFailed (fields.extra_rank.val * 8)
                          else if !allocGr r then .allocFailed (fields.grid_rank.val * 8)
                          else .allocFailed (fields.n.val * 8)) := by
                        unfold v1ReadVecAllocFailure at herr
                        cases hG : allocG r <;> cases hE : allocE r <;> cases hGr : allocGr r <;>
                          cases hP : allocP r <;> simp [hG, hE, hGr, hP] at herr <;> exact herr.symm
                      have herrNe : err ≠ .ok := by
                        rw [herrEq]; cases allocG r <;> cases allocE r <;> cases allocGr r <;> simp
                      refine ⟨herrEq, fun peerOk hpeerF => ?_⟩
                      obtain ⟨wM, hwM, hM⟩ := phase_step sem peerOk r
                      refine ⟨wM, hwM, fun redM hredM => ?_⟩
                      obtain ⟨mOk, hmOk, hmIff⟩ := hM redM hredM
                      have hmF : mOk = false := Bool.eq_false_iff.mpr fun ht => by
                        have := hmIff.mp ht r; rw [hpeerF] at this; cases this
                      refine ⟨mOk, hmOk, hmF, fun localRes hloc => ?_⟩
                      unfold agreeMetaResult; rw [hmF, hloc]
                      cases err <;> simp at herrNe ⊢
                    · intro hrvNone global extra grid perm width hgl hex hgr hpm hwd
                      rw [hhdrEq r] at hgl hex hgr hpm
                      obtain ⟨sh, g, p, e, ar, hsh, hgr', hp, he', har, harF, harT⟩ :=
                        hresT hrt' global extra grid perm width hgl hex hgr hpm hwd
                      dsimp only
                      set f := v1FileOf (pfxIn 0) (fs r).val (global.val.map (·.val))
                        (extra.val.map (·.val)) (grid.val.map (·.val)) (perm.val.map (·.val))
                      set v : Requested := ⟨vglobal.val.map (·.val), vextra.val.map (·.val),
                        vcode.val, vwidth.val⟩
                      set localRes : Fin k → V1ReadMetaOutcome := fun s =>
                        match v1ReadVecAllocFailure fields.n.val fields.extra_rank.val
                            fields.grid_rank.val (allocG s) (allocE s) (allocGr s) (allocP s) with
                        | some err => err
                        | none => V1ReadMetaOutcome.ofCheck (f.read v)
                      obtain ⟨wM, hwM, hM⟩ := phase_step sem (fun s => decide (localRes s = .ok)) r
                      have hlocOkIff : ∀ s, localRes s = .ok ↔
                          f.read v = .ok () ∧
                            allocG s = true ∧ allocE s = true ∧ allocGr s = true ∧ allocP s = true := by
                        intro s
                        dsimp only [localRes]
                        cases hrv : v1ReadVecAllocFailure fields.n.val fields.extra_rank.val
                            fields.grid_rank.val (allocG s) (allocE s) (allocGr s) (allocP s) with
                        | none =>
                          have h4 := (v1ReadVecAllocFailure_eq_none_iff _ _ _ _ _ _ _).mp hrv
                          cases hf : f.read v with
                          | ok u => cases u; simp [V1ReadMetaOutcome.ofCheck, h4]
                          | error e' => simp [V1ReadMetaOutcome.ofCheck]
                        | some err =>
                          have hnot4 : ¬ (allocG s = true ∧ allocE s = true ∧ allocGr s = true ∧ allocP s = true) := fun h4 => by
                            rw [(v1ReadVecAllocFailure_eq_none_iff _ _ _ _ _ _ _).mpr h4] at hrv; cases hrv
                          have herrNe : err ≠ .ok :=
                            v1ReadVecAllocFailure_some_ne_ok _ _ _ _ _ _ _ err hrv
                          exact ⟨fun h => absurd h herrNe, fun h => absurd h.2 hnot4⟩
                      refine ⟨sh, g, p, e, ar, hsh, hgr', hp, he', har, harF, fun harOk => ?_,
                        wM, hwM, fun redM hredM => ?_⟩
                      · obtain ⟨es, gs, vw, hes, hgs, hvw, -, hvwF, hvwT⟩ := harT harOk
                        exact ⟨es, gs, vw, hes, hgs, hvw, hvwF, hvwT⟩
                      · obtain ⟨mOk, hmOk, hmIff⟩ := hM redM hredM
                        refine ⟨mOk, hmOk, ?_, ?_⟩
                        · rw [hmIff]
                          constructor
                          · intro hall
                            have hr' := (hlocOkIff r).mp (of_decide_eq_true (hall r))
                            refine ⟨hr'.1, fun s => ((hlocOkIff s).mp (of_decide_eq_true (hall s))).2⟩
                          · rintro ⟨hfr, hall⟩ s
                            exact decide_eq_true ((hlocOkIff s).mpr ⟨hfr, hall s⟩)
                        · unfold agreeMetaResult
                          dsimp only [localRes]
                          rw [hrvNone]
                          cases hf : f.read v with
                          | ok u => cases u; cases mOk <;> rfl
                          | error e' =>
                            have hmF : mOk = false := Bool.eq_false_iff.mpr fun ht => by
                              have := (hlocOkIff r).mp (of_decide_eq_true (hmIff.mp ht r))
                              rw [hf] at this; cases this.1
                            simp [hmF, V1ReadMetaOutcome.ofCheck]

/-! ## 6. Concrete finite-list `MpiSemantics 2` satisfiability witnesses -/

/-- Canonical 2-rank finite-list `MpiSemantics` instance. -/
def listMpiSem2 : MpiSemantics 2 where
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

/-- Concrete witness for `catalog_lengthOk_final`: a 128-byte all-zero fixture is rejected at
`v1_check_identity` with `Malformed("header")`, NOT `Malformed("header bounds")`. -/
theorem catalog_lengthOk_witness_zero_identity :
    let pfx : Array Std.U8 96#usize := Array.repeat 96#usize 0#u8
    ∃ pin m w s_com,
      v1_prefix_in_file 128#u64 = ok pin ∧ pin = true ∧
      check_v1_magic_and_version pfx = ok m ∧
      read_v1_commit_word pfx = ok w ∧
      SchemaKernel.commit_state w = ok s_com ∧
      catalogIdentityOf m s_com = .error (.malformed .header) := by
  intro pfx
  obtain ⟨pin, hpin, _, hpinT⟩ := catalog_lengthOk_final 128#u64 [] [] [] [] 8#u64 0#u64
  have hpt : pin = true := by
    have hs := V1HeaderRefinement.v1_prefix_in_file_eq 128#u64
    rw [hpin, ok.injEq] at hs; rw [hs]; decide
  obtain ⟨_, hrest⟩ := hpinT hpt
  obtain ⟨m, w, s_com, hm, hw, hs_com, hbad, _⟩ := hrest pfx
  have hne : catalogIdentityOf m s_com ≠ .ok () := by
    have hm' := check_v1_magic_and_version_spec pfx
    rw [hm, ok.injEq] at hm'
    have hbadM : (pfx.val.take 8).map (·.val) ≠ MpiProtocolKernelRefinement.v1Magic := by
      decide
    rw [ite_eq_left hbadM] at hm'
    rw [hm']; simp [catalogIdentityOf]
  exact ⟨pin, m, w, s_com, hpin, hpt, hm, hw, hs_com, hbad hne⟩

/-- Concrete 2-rank witness for `read_composed_final`: when ranks disagree on file size
(`128` vs `256`), `values_equal_u64` returns `false` and both ranks return `.fileSizeDiffers`. -/
theorem read_composed_witness_size_mismatch (r : Fin 2) :
    let fs : Fin 2 → Std.U64 := ![128#u64, 256#u64]
    let fsSlice : Fin 2 → Slice Std.U64 := fun s => mkSlice [fs s] (by have := usize_max_ge; simp; omega)
    let minFs : Slice Std.U64 := mkSlice [128#u64] (by have := usize_max_ge; simp; omega)
    let maxFs : Slice Std.U64 := mkSlice [256#u64] (by have := usize_max_ge; simp; omega)
    wireU64 minFs = listMpiSem2.allreduceMin (fun s => wireU64 (fsSlice s)) r ∧
    wireU64 maxFs = listMpiSem2.allreduceMax (fun s => wireU64 (fsSlice s)) r ∧
    values_equal_u64 minFs maxFs = ok false ∧
    (if false then V1ReadMetaOutcome.ok else .fileSizeDiffers) = .fileSizeDiffers := by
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
    read_composed_final listMpiSem2 listMpiSem2 (fun s => some (fs s)) emptySlice emptySlice 10#u64 8#usize r
  have hw1 : ∀ s, wSz s = 1#i32 := fun s => ok_inj ((hwSz s).symm.trans rfl)
  have hred1 : [(1#i32).val] = listMpiSem2.allreduceMin (fun s => [(wSz s).val]) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]
    simp [Fin.univ_succ, hw1]
  obtain ⟨szOk, _, hszIff, -, hszT⟩ := hSz 1#i32 hred1
  have hszTrue : szOk = true := hszIff.mpr (fun _ => rfl)
  obtain ⟨fsEq, hfsEq, hfsIff, hfsF, -⟩ :=
    hszT hszTrue fs (fun _ => rfl) fsSlice hwire minFs maxFs hmin hmax
  have hfsFalse : fsEq = false := Bool.eq_false_iff.mpr fun ht => by
    have h01 := congrArg (·.val) ((hfsIff.mp ht 0).trans (hfsIff.mp ht 1).symm)
    simp [fs] at h01
  have hres := (hfsF hfsFalse).2
  rw [hfsFalse] at hfsEq hres
  exact ⟨hmin, hmax, hfsEq, hres⟩

/-- Concrete 2-rank witness for `read_composed_final`: when rank 1 fails `MPI_Bcast` on the
duplicate communicator with error code `-5`, rank 1 returns `.mpiBcast .prefixBcast (-5)` and
rank 0 returns `.precondition .prefixBcast`. -/
theorem read_composed_witness_prefix_bcast_error :
    let code : Std.I32 := IScalar.ofIntCore (ty := .I32) (-5) (by decide)
    let bcastErr : Fin 2 → Option Std.I32 := ![none, some code]
    v1ReadBcastResult .prefixBcast bcastErr false 0 = .precondition .prefixBcast ∧
    v1ReadBcastResult .prefixBcast bcastErr false 1 = .mpiBcast .prefixBcast (-5) := by
  decide

end PencilSpec.Impl.Io.V1ProtocolRefinement
