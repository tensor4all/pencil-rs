import Aeneas
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.ScalarStatusRefinement
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon

/-!
# MPI v1 header decisions (#445, PR 8e2)

`mpi_io::Header::parse_prefix`, `validate_arrays` and `matches_view` pass the results of the
kernels in other files (`schema_kernel`, `format_kernel`, the scalar tables) to the decision
kernels `v1_prefix_check`, `v1_arrays_check` and `v1_view_check` of `mpi_protocol_kernel`, which
fix the order of the checks. `read_mpi_inner` gates the prefix and header reads with
`v1_prefix_in_file` and `v1_header_in_file`. The finals below compose the refinements of every
kernel with the wrapper's error mapping (`v1_check_defect`, `header_error`, written out as Lean
functions) and state `HeaderDecisions.V1File`.
-/

namespace PencilSpec.Impl.Io.V1HeaderRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement (v1FileOf read_v1_prefix_fields_spec
  v1_ranks_valid_spec v1_expected_header_len_spec v1ExpectedSpec check_v1_magic_and_version_spec
  check_v1_reserved_spec check_payload_tail_spec)
open PencilSpec.Impl.Io.ScalarStatusRefinement (widthU64 statusOfKernel)
open PencilSpec.Impl.Io.IoDecisionsRefinement (acceptOf)
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Io.HeaderDecisions
open PencilSpec.Algorithm.Io.IoSession.NamedScan (wordMax)

/-! ## The wrapper's error mapping at the model's granularity -/

/-- `v1_check_defect` followed by `header_error`: a retired type keeps its code, every other
decision defect is an invalid file. -/
def defectOf (code : ℕ) : V1HeaderCheckError → HeaderError
  | .RetiredScalar => .unsupportedScalar code
  | _ => .failed .invalidFile

def checkOf (code : ℕ) : core.result.Result Unit V1HeaderCheckError → Check
  | .Ok () => .ok ()
  | .Err e => .error (defectOf code e)

/-- `v1_check_identity` followed by `header_error`: a bad magic or version is an invalid file,
then the commit marker (`acceptOf`). -/
def identityOf (m : core.result.Result Unit MpiProtocolKernelError)
    (s : SchemaKernel.CommitStateKernel) : Check :=
  match m with
  | .Ok () => acceptOf s
  | .Err _ => .error (.failed .invalidFile)

/-! ## `v1_prefix_check` -/

/-- The rank gate of `v1_prefix_check` with the caller's `combined_rank_in_range` verdict. -/
def ranksSpec (a : Bool) (n e g : ℕ) (catalog : Bool) : Bool :=
  a && decide (n + e ≤ 1024 ∧ g ≤ 1024 ∧ if catalog then n ≠ 0 ∧ g ≠ 0 else g ≤ n)

/-- The type branch of `v1_prefix_check`. -/
def typeCheckOf : StoredScalarStatus → core.result.Result Unit V1HeaderCheckError
  | .Supported => .Ok ()
  | .Retired => .Err .RetiredScalar
  | .Unknown => .Err .TypeDescriptor

/-- `v1_prefix_check` on natural numbers, with the scalar status `st` of the type. -/
def prefixCheckSpec (hl n e g off : ℕ) (a : Bool) (st : StoredScalarStatus) (catalog : Bool) :
    core.result.Result Unit V1HeaderCheckError :=
  if ranksSpec a n e g catalog = false then .Err .RankBound
  else if ¬ (hl = 96 + 8 * (n + e + g + n) ∧ hl ≤ 1024 * 1024) then .Err .HeaderLength
  else if catalog then
    (match typeCheckOf st with
     | .Ok () => if off = hl then .Ok () else .Err .PayloadOffset
     | .Err x => .Err x)
  else if off = hl then typeCheckOf st else .Err .PayloadOffset

theorem v1_prefix_check_eq (fields : V1PrefixFields) (a : Bool) (sup ret : Std.U64)
    (catalog : Bool) (st : StoredScalarStatus)
    (hst : scalar_status sup ret fields.width false = ok st) :
    v1_prefix_check fields a sup ret catalog =
      ok (prefixCheckSpec fields.header_len.val fields.n.val fields.extra_rank.val
        fields.grid_rank.val fields.payload_offset.val a st catalog) := by
  unfold v1_prefix_check prefixCheckSpec ranksSpec
  cases a
  · simp
  simp only [Bool.true_and, ↓reduceIte, v1_ranks_valid_spec]
  by_cases hr : fields.n.val + fields.extra_rank.val ≤ 1024 ∧ fields.grid_rank.val ≤ 1024 ∧
      if catalog = true then fields.n.val ≠ 0 ∧ fields.grid_rank.val ≠ 0
      else fields.grid_rank.val ≤ fields.n.val
  swap
  · simp [hr]
  simp only [hr, bind_ok]
  obtain ⟨r, hrr, hv⟩ := v1_expected_header_len_spec fields.n fields.extra_rank fields.grid_rank
  unfold v1ExpectedSpec at hv
  rw [ite_not_taken (by omega), ite_not_taken (by omega)] at hv
  cases r with
  | Err _ => simp [resultVal] at hv
  | Ok len =>
    simp only [resultVal, core.result.Result.Ok.injEq] at hv
    rw [hrr, max_header_bytes_eq]
    simp only [bind_ok, hst]
    by_cases hl : fields.header_len.val = 96 + 8 * (fields.n.val + fields.extra_rank.val +
        fields.grid_rank.val + fields.n.val) ∧ fields.header_len.val ≤ 1024 * 1024
    · have hne : ¬ fields.header_len ≠ len := by rw [ne_eq, not_not, u64_eq_iff]; omega
      have hgt : ¬ fields.header_len > 1048576#u64 := by
        simp only [gt_iff_lt, UScalar.lt_equiv, not_lt]; simp; omega
      simp only [bne_iff_ne, hne, ↓reduceIte, hgt, hl, and_self]
      cases catalog <;> cases st <;> simp only [u64_eq_iff, typeCheckOf] <;> split_ifs <;> simp_all
    · simp only [hl, not_false_eq_true, ↓reduceIte]
      by_cases he : fields.header_len.val = len.val
      · have hgt : fields.header_len > 1048576#u64 := by
          simp only [gt_iff_lt, UScalar.lt_equiv]; simp; omega
        simp [u64_eq_iff, he, hgt]
      · simp [he]


theorem scalar_status_ok (sup ret w : Std.U64) (strict : Bool) :
    ∃ st, scalar_status sup ret w strict = ok st := by
  unfold scalar_status; split_ifs <;> simp

/-- The rank verdict of `prefixCheckSpec`: `RankBound` exactly when the rank gate fails. -/
theorem prefixCheckSpec_rankBound (hl n e g off : ℕ) (a : Bool) (st : StoredScalarStatus)
    (catalog : Bool) :
    prefixCheckSpec hl n e g off a st catalog = .Err .RankBound ↔ ranksSpec a n e g catalog = false := by
  unfold prefixCheckSpec
  cases ranksSpec a n e g catalog
  · simp
  · simp only [Bool.true_eq_false, ↓reduceIte, iff_false]
    split_ifs <;> cases st <;> simp [typeCheckOf]

/-- Once the rank gate passes, `prefixCheckSpec` reports `HeaderLength` exactly for a header
length that is not the exact length or exceeds `MAX_HEADER_BYTES`. -/
theorem prefixCheckSpec_headerLength (hl n e g off : ℕ) (a : Bool) (st : StoredScalarStatus)
    (catalog : Bool) (ranks : ranksSpec a n e g catalog = true) :
    prefixCheckSpec hl n e g off a st catalog = .Err .HeaderLength ↔
      ¬ (hl = 96 + 8 * (n + e + g + n) ∧ hl ≤ 1024 * 1024) := by
  unfold prefixCheckSpec
  simp only [ranks, Bool.true_eq_false, ↓reduceIte]
  by_cases hlen : hl = 96 + 8 * (n + e + g + n) ∧ hl ≤ 1024 * 1024
  · rw [ite_not_taken (not_not.2 hlen)]
    simp only [hlen]
    split_ifs <;> cases st <;> simp [typeCheckOf] <;> omega
  · rw [ite_taken hlen]; simp [hlen]

/-! ## Finals -/

/-- `Header::parse_prefix`'s rank gate in read mode (`catalog = false`): the
`combined_rank_in_range` and `v1_ranks_valid` verdicts of the prefix fields together are
`V1File.ranksOk`, and `v1_prefix_check`, given the first, reports `RankBound` exactly when
`ranksOk` fails, whatever the scalar table widths. -/
theorem ranksOk_final (pfx : Array Std.U8 96#usize) (size : ℕ) (global extra grid perm : List ℕ)
    (sup ret : Std.U64) :
    ∃ fields a b d, read_v1_prefix_fields pfx = ok fields ∧
      SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
      v1_ranks_valid fields.n fields.extra_rank fields.grid_rank false = ok b ∧
      v1_prefix_check fields a sup ret false = ok d ∧
      (a && b) = (v1FileOf pfx size global extra grid perm).ranksOk ∧
      (d = .Err .RankBound ↔ (v1FileOf pfx size global extra grid perm).ranksOk = false) := by
  obtain ⟨fields, read, -, hn, -, -, he, -, -, hg⟩ := read_v1_prefix_fields_spec pfx
  obtain ⟨st, hst⟩ := scalar_status_ok sup ret fields.width false
  have ha := (SchemaKernelRefinement.combined_rank_in_range_iff fields.n fields.extra_rank).2.1
  have hr : ranksSpec (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) fields.n.val
      fields.extra_rank.val fields.grid_rank.val false =
      (v1FileOf pfx size global extra grid perm).ranksOk := by
    simp only [ranksSpec, v1FileOf, V1File.ranksOk, hn, he, hg, Bool.false_eq_true, ↓reduceIte]
    apply Bool.eq_iff_iff.2
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · intro h; exact decide_eq_true ⟨by omega, by omega⟩
    · intro h; have := of_decide_eq_true h; omega
  refine ⟨fields, _, _, _, read, ha, v1_ranks_valid_spec _ _ _ false,
    v1_prefix_check_eq fields _ sup ret false st hst, ?_, ?_⟩
  · rw [← hr]; simp only [ranksSpec, Bool.false_eq_true, ↓reduceIte]
  · rw [prefixCheckSpec_rankBound, hr]

/-- The expected header length of `Header::parse_prefix` in both modes: wherever
`v1_ranks_valid` accepts the ranks (the catalog gate included, e.g. ranks `(1, 0, 2)`),
`v1_expected_header_len` is `96 + 8 * (n + extra + grid + n)` without overflow, and `V1File.lengthOk`
is the comparison of the declared length with it and with `MAX_HEADER_BYTES`. -/
theorem lengthOk_expected_final (pfx : Array Std.U8 96#usize) (size : ℕ)
    (global extra grid perm : List ℕ) (catalog : Bool) :
    ∃ fields b, read_v1_prefix_fields pfx = ok fields ∧
      v1_ranks_valid fields.n fields.extra_rank fields.grid_rank catalog = ok b ∧
      (b = true → ∃ len,
        v1_expected_header_len fields.n fields.extra_rank fields.grid_rank = ok (.Ok len) ∧
        len.val = 96 + 8 * ((v1FileOf pfx size global extra grid perm).rank +
          (v1FileOf pfx size global extra grid perm).extraRank +
          (v1FileOf pfx size global extra grid perm).gridRank +
          (v1FileOf pfx size global extra grid perm).rank) ∧
        ((v1FileOf pfx size global extra grid perm).lengthOk = true ↔
          fields.header_len = len ∧ fields.header_len.val ≤ 1024 * 1024)) := by
  obtain ⟨fields, read, hlen, hn, -, -, he, -, -, hg⟩ := read_v1_prefix_fields_spec pfx
  refine ⟨fields, _, read, v1_ranks_valid_spec _ _ _ catalog, fun hb => ?_⟩
  simp only [decide_eq_true_eq] at hb
  obtain ⟨r, hr, hv⟩ := v1_expected_header_len_spec fields.n fields.extra_rank fields.grid_rank
  unfold v1ExpectedSpec at hv
  rw [ite_not_taken (by omega), ite_not_taken (by omega)] at hv
  cases r with
  | Err _ => simp [resultVal] at hv
  | Ok len =>
    simp only [resultVal, core.result.Result.Ok.injEq] at hv
    refine ⟨len, hr, ?_, ?_⟩
    · simp only [v1FileOf, ← hn, ← he, ← hg, hv]; ring
    · simp only [v1FileOf, V1File.lengthOk, decide_eq_true_eq, u64_eq_iff, ← hlen, ← hn,
        ← he, ← hg, hv]
      omega

/-- The Rust comparison of `Header::parse_prefix` (`f.header_len != expected ||
f.header_len > MAX_HEADER_BYTES`), now inside `v1_prefix_check`, in both modes: when the rank gate
fails the comparison is not reached (`RankBound`); when it passes, `v1_prefix_check` reports
`HeaderLength` exactly when `V1File.lengthOk` fails, whatever the scalar table widths. -/
theorem lengthOk_final (pfx : Array Std.U8 96#usize) (size : ℕ)
    (global extra grid perm : List ℕ) (sup ret : Std.U64) (catalog : Bool) :
    ∃ fields a b d, read_v1_prefix_fields pfx = ok fields ∧
      SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
      v1_ranks_valid fields.n fields.extra_rank fields.grid_rank catalog = ok b ∧
      v1_prefix_check fields a sup ret catalog = ok d ∧
      ((a && b) = false → d = .Err .RankBound) ∧
      ((a && b) = true → ∃ len,
        v1_expected_header_len fields.n fields.extra_rank fields.grid_rank = ok (.Ok len) ∧
        (d = .Err .HeaderLength ↔
          (v1FileOf pfx size global extra grid perm).lengthOk = false)) := by
  obtain ⟨fields, read, hlen, hn, -, -, he, -, -, hg⟩ := read_v1_prefix_fields_spec pfx
  obtain ⟨st, hst⟩ := scalar_status_ok sup ret fields.width false
  have ha := (SchemaKernelRefinement.combined_rank_in_range_iff fields.n fields.extra_rank).2.1
  have hab : ranksSpec (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) fields.n.val
      fields.extra_rank.val fields.grid_rank.val catalog =
      (decide (fields.n.val + fields.extra_rank.val ≤ 1024) &&
        decide (fields.n.val + fields.extra_rank.val ≤ 1024 ∧ fields.grid_rank.val ≤ 1024 ∧
          if catalog = true then fields.n.val ≠ 0 ∧ fields.grid_rank.val ≠ 0
          else fields.grid_rank.val ≤ fields.n.val)) := rfl
  refine ⟨fields, _, _, _, read, ha, v1_ranks_valid_spec _ _ _ catalog,
    v1_prefix_check_eq fields _ sup ret catalog st hst, fun h => ?_, fun h => ?_⟩
  · rw [prefixCheckSpec_rankBound, hab, h]
  · obtain ⟨fields', b, read', hb, hlenOk⟩ :=
      lengthOk_expected_final pfx size global extra grid perm catalog
    rw [read, ok.injEq] at read'
    subst read'
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨len, hl, -, hiff⟩ := hlenOk (by
      rw [v1_ranks_valid_spec, ok.injEq] at hb; rw [← hb]; simpa using h.2)
    refine ⟨len, hl, ?_⟩
    rw [prefixCheckSpec_headerLength _ _ _ _ _ _ _ _ (by rw [hab]; simpa using h)]
    rw [Bool.eq_false_iff, ne_eq, hiff, u64_eq_iff]
    obtain ⟨r, hr, hv⟩ := v1_expected_header_len_spec fields.n fields.extra_rank fields.grid_rank
    rw [hl, ok.injEq] at hr; subst hr
    simp only [resultVal, v1ExpectedSpec] at hv
    split_ifs at hv
    simp only [core.result.Result.Ok.injEq] at hv
    omega


/-- The read-mode decision after the identity check, at the model's granularity. -/
theorem checkOf_prefix_read (hl n e g off code : ℕ) (a : Bool) (st : StoredScalarStatus) :
    checkOf code (prefixCheckSpec hl n e g off a st false) =
      (do
        require (ranksSpec a n e g false) (.failed .invalidFile)
        require (decide (hl = 96 + 8 * (n + e + g + n) ∧ hl ≤ 1024 * 1024)) (.failed .invalidFile)
        require (off == hl) (.failed .invalidFile)
        match statusOfKernel st with
        | .supported => .ok ()
        | .retired => .error (.unsupportedScalar code)
        | .unknown => .error (.failed .invalidFile) : Check) := by
  unfold prefixCheckSpec
  cases ranksSpec a n e g false
  · rfl
  by_cases hlen : hl = 96 + 8 * (n + e + g + n) ∧ hl ≤ 1024 * 1024
  · rw [decide_eq_true hlen, ite_not_taken (not_not.2 hlen)]
    by_cases hoff : off = hl
    · subst hoff
      simp only [↓reduceIte, beq_self_eq_true, Bool.true_eq_false, Bool.false_eq_true]
      cases st <;> rfl
    · simp only [hoff, ↓reduceIte, Bool.true_eq_false, Bool.false_eq_true,
        show (off == hl) = false from beq_eq_false_iff_ne.2 hoff]
      rfl
  · rw [decide_eq_false hlen, ite_taken hlen]; rfl

/-- `v1_check_identity` before the rest of a decision: the magic, the version, then the commit
marker. -/
theorem identity_bind (M : Prop) [Decidable M] (V : ℕ) (s : SchemaKernel.CommitStateKernel)
    (k : Unit → Check) :
    (identityOf (if ¬ M then .Err .InvalidMagic else if V ≠ 4 then .Err .InvalidVersion
      else .Ok ()) s).bind k =
      (require (decide M) (.failed .invalidFile) >>= fun _ =>
        require (V == 4) (.failed .invalidFile) >>= fun _ => acceptOf s >>= k) := by
  by_cases hm : M
  · by_cases hv : V = 4
    · subst hv; simp [hm, identityOf]; rfl
    · simp [hm, hv, identityOf, show (V == 4) = false from beq_eq_false_iff_ne.2 hv]; rfl
  · simp [hm, identityOf]; rfl

/-- `Header::parse_prefix` in read mode (`catalog = false`, the mode of `read_mpi_inner` and of
`decode_inner(.., None)`): `v1_check_identity` (magic and version, then the commit marker), then
`v1_prefix_check` with the `combined_rank_in_range` verdict and the scalar table widths of the
type code, mapped by `v1_check_defect` and `header_error`, is `V1File.parsePrefix` of the prefix. -/
theorem parsePrefix_final (pfx : Array Std.U8 96#usize) (size : ℕ)
    (global extra grid perm : List ℕ) :
    ∃ fields m w s a sw rw b st d,
      read_v1_prefix_fields pfx = ok fields ∧
      check_v1_magic_and_version pfx = ok m ∧
      read_v1_commit_word pfx = ok w ∧ SchemaKernel.commit_state w = ok s ∧
      SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
      ScalarCodeKernel.scalar_width fields.type_code = ok sw ∧
      FormatKernel.retired_scalar_width fields.type_code = ok rw ∧
      v1_ranks_valid fields.n fields.extra_rank fields.grid_rank false = ok b ∧
      scalar_status (widthU64 sw) (widthU64 rw) fields.width false = ok st ∧
      v1_prefix_check fields a (widthU64 sw) (widthU64 rw) false = ok d ∧
      (identityOf m s).bind (fun _ => checkOf fields.type_code.val d) =
        (v1FileOf pfx size global extra grid perm).parsePrefix := by
  obtain ⟨fields, read, hlen, hn, hcode, hwidth, he, ho, -, hg⟩ := read_v1_prefix_fields_spec pfx
  obtain ⟨w, s, hw, hwv, hs, hacc⟩ := IoDecisionsRefinement.acceptCommit_v1_final pfx
  obtain ⟨sw, rw, st, hsw, hrw, hst, htype⟩ :=
    ScalarStatusRefinement.checkType_mpiV1_final fields.type_code fields.width
  have ha := (SchemaKernelRefinement.combined_rank_in_range_iff fields.n fields.extra_rank).2.1
  refine ⟨fields, _, w, s, _, sw, rw, _, st, _, read, check_v1_magic_and_version_spec pfx, hw,
    hs, ha, hsw, hrw, v1_ranks_valid_spec _ _ _ false, hst,
    v1_prefix_check_eq fields _ _ _ false st hst, ?_⟩
  rw [checkOf_prefix_read]
  have hranks : (v1FileOf pfx size global extra grid perm).ranksOk =
      ranksSpec (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) fields.n.val
        fields.extra_rank.val fields.grid_rank.val false := by
    simp only [ranksSpec, v1FileOf, V1File.ranksOk, hn, he, hg, Bool.false_eq_true, ↓reduceIte]
    apply Bool.eq_iff_iff.2
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · intro h; have := of_decide_eq_true h; exact ⟨by omega, by omega, by omega, by omega⟩
    · intro h; exact decide_eq_true ⟨by omega, by omega⟩
  have hlenOk : (v1FileOf pfx size global extra grid perm).lengthOk =
      decide (fields.header_len.val = 96 + 8 * (fields.n.val + fields.extra_rank.val +
        fields.grid_rank.val + fields.n.val) ∧ fields.header_len.val ≤ 1024 * 1024) := by
    simp only [v1FileOf, V1File.lengthOk, hlen, hn, he, hg]
    exact decide_eq_decide.mpr Iff.rfl
  have hoff : ((v1FileOf pfx size global extra grid perm).payloadOffset ==
      (v1FileOf pfx size global extra grid perm).headerLen) =
      (fields.payload_offset.val == fields.header_len.val) := by
    simp only [v1FileOf, hlen, ho]
  have hct : checkType (v1FileOf pfx size global extra grid perm).code
      (v1FileOf pfx size global extra grid perm).width = (match statusOfKernel st with
        | .supported => .ok ()
        | .retired => .error (.unsupportedScalar fields.type_code.val)
        | .unknown => .error (.failed .invalidFile) : Check) := by
    simp only [v1FileOf, ← hcode, ← hwidth]; exact htype.2
  have hcommit : acceptCommit (v1FileOf pfx size global extra grid perm).commit = acceptOf s := by
    simp only [v1FileOf, ← hwv]; exact hacc
  unfold V1File.parsePrefix
  rw [hranks, hlenOk, hoff, hct, hcommit,
    show (v1FileOf pfx size global extra grid perm).magicOk =
      decide ((pfx.val.take 8).map (·.val) = MpiProtocolKernelRefinement.v1Magic) from rfl,
    show (v1FileOf pfx size global extra grid perm).version = wordAt pfx.val 8 from rfl]
  exact identity_bind _ _ s _

/-! ## `v1_arrays_check` -/

/-- The payload-size branch of `v1_arrays_check` and `V1File.arraysOk`. -/
def payloadOk (e : Option ℕ) (width bytes : ℕ) : Bool :=
  e.any fun count => decide (count * width ≤ wordMax ∧ count * width = bytes)

theorem v1_arrays_check_eq (s g p : Bool) (e : Option Std.U64) (w b : Std.U64) :
    v1_arrays_check s g p e w b = ok (if (s && g && p) = false then .Err .HeaderMetadata else
      match e with
      | none => .Err .PayloadElements
      | some el => if payloadOk (some el.val) w.val b.val then .Ok () else .Err .PayloadBytes) := by
  unfold v1_arrays_check
  cases s <;> cases g <;> cases p <;> simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_false,
    Bool.and_true, Bool.true_eq_false]
  cases e with
  | none => rfl
  | some el =>
    have hchk := U64.checked_mul_bv_spec el w
    have hwm : wordMax = 2 ^ 64 - 1 := rfl
    rw [u64_max_eq] at hchk
    simp only [lift, bind_ok, payloadOk, Option.any_some]
    cases h : el.checked_mul w with
    | none =>
      rw [h] at hchk
      have hn : ¬ (el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val) := by omega
      simp [hn]
    | some bytes =>
      rw [h] at hchk; obtain ⟨hle, hb, _⟩ := hchk
      by_cases hbe : bytes.val = b.val
      · have hy : el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val := by omega
        simp [hy, u64_eq_iff, hbe]; omega
      · have hn : ¬ (el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val) := by omega
        simp [hn, hbe]

/-- `validate_arrays` computes each verdict only once the preceding ones passed: the kernel
rejects before it reads a later one. -/
theorem v1_arrays_check_short (s g p : Bool) (e : Option Std.U64) (w b : Std.U64) :
    v1_arrays_check s (s && g) (s && g && p) (if (s && g && p) then e else none) w b =
      v1_arrays_check s g p e w b := by
  rw [v1_arrays_check_eq, v1_arrays_check_eq]
  cases s <;> cases g <;> cases p <;> rfl

/-- `Result::is_ok`, which `validate_arrays` applies to the `check_writer_grid` result. -/
def isOk {ε : Type} : core.result.Result Unit ε → Bool
  | .Ok () => true
  | .Err _ => false

/-- The file of a decoded header: `validate_arrays` reads the arrays, the width and the payload
size of `Header`, which `decode_inner` cut from the header bytes and the prefix fields. -/
structure HeaderOf (f : V1File) (global extra grid perm : Slice Std.U64) (width : Std.Usize)
    (payload : Std.U64) : Prop where
  global : f.global = global.val.map (·.val)
  extra : f.extra = extra.val.map (·.val)
  grid : f.grid = grid.val.map (·.val)
  perm : f.perm = perm.val.map (·.val)
  width : f.width = width.val
  payload : f.payloadBytes = payload.val

/-- `Header::validate_arrays`: the `valid_shape`, `check_writer_grid` (accepted when `Ok`) and
`is_permutation` verdicts of the stored arrays and the zero-first count of `global ++ extra`, each
computed only once the preceding ones passed (`false`, or `None` for the count, otherwise), passed
to `v1_arrays_check` with the stored width and payload size, accept exactly when `V1File.arraysOk`
holds. -/
theorem arraysOk_final (f : V1File) (global extra grid perm : Slice Std.U64) (width : Std.Usize)
    (payload : Std.U64) (h : HeaderOf f global extra grid perm width payload) :
    ∃ s g p e d, FormatKernel.valid_shape global = ok s ∧
      SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
      FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
      FormatKernel.element_count_u64_two global extra = ok e ∧
      v1_arrays_check s (s && isOk g) (s && isOk g && p) (if (s && isOk g && p) then e else none)
        (UScalar.cast .U64 width) payload = ok d ∧
      (d = .Ok () ↔ f.arraysOk = true) := by
  obtain ⟨s, hs⟩ : ∃ s, FormatKernel.valid_shape global = ok s := by
    obtain ⟨v, hv, -⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
    exact ⟨v, hv⟩
  have hsv := (FormatKernelRefinement.valid_shape_refines_spec global s).1 hs
  obtain ⟨g, hg, -, -, hgok⟩ :=
    SchemaKernelRefinement.check_writer_grid_refines_both_backends grid (Slice.len global)
  obtain ⟨-, e, he, hev, -⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global extra
  refine ⟨s, g, _, e, _, hs, hg, FormatKernelRefinement.is_permutation_refines_spec perm _, he,
    (v1_arrays_check_short _ _ _ _ _ _).trans (v1_arrays_check_eq _ _ _ _ _ _), ?_⟩
  have hshape : s = (!f.global.isEmpty && (elementCountImpl wordMax f.global).isSome) := by
    have hz := elementCountImpl_refines_spec (cap := U64.max) u64_max_pos (global.val.map (·.val))
    unfold ZeroFirstCheckedProductSpec at hz
    rw [h.global, Bool.eq_iff_iff, hsv]
    simp only [ne_eq, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
      List.map_eq_nil_iff, Option.isSome_iff_exists, wordMax, ← u64_max_eq, hz]
    unfold ZeroFirstCheckedProductSpec
    constructor <;> rintro ⟨h1, n, h2⟩ <;> exact ⟨h1, n, h2.symm⟩
  have hgrid : (isOk g) =
      (!f.grid.isEmpty && decide (f.grid.length ≤ f.global.length) && f.grid.all (0 < ·) &&
        decide (f.grid.prod ≤ wordMax)) := by
    rw [Bool.eq_iff_iff]
    have hok : isOk g = true ↔ g = .Ok () := by
      cases g <;> simp [isOk]
    rw [hok, hgok, h.grid, h.global]
    simp only [ne_eq, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
      List.map_eq_nil_iff, decide_eq_true_eq, List.length_map, Slice.length, Slice.len_val,
      List.all_eq_true, wordMax, ← u64_max_eq]
    constructor
    · rintro ⟨h1, h2, h3, h4⟩
      refine ⟨⟨⟨h1, h2⟩, h3⟩, ?_⟩
      unfold ZeroFirstCheckedProductSpec at h4
      have hz : 0 ∉ grid.val.map (·.val) := fun hm => Nat.lt_irrefl 0 (h3 0 hm)
      split_ifs at h4 with ha
      simp_all
    · rintro ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩
      refine ⟨h1, h2, h3, ?_⟩
      unfold ZeroFirstCheckedProductSpec
      have hz : 0 ∉ grid.val.map (·.val) := fun hm => Nat.lt_irrefl 0 (h3 0 hm)
      simp [hz, h4]
  have hperm : isPermutationImpl (Slice.len global).val (perm.val.map (·.val)) =
      isPermutationImpl f.global.length f.perm := by
    rw [h.perm, h.global]; simp
  have hpay : (match e with
      | none => (.Err .PayloadElements : core.result.Result Unit V1HeaderCheckError)
      | some el => if payloadOk (some el.val) (UScalar.cast .U64 width).val payload.val then .Ok ()
        else .Err .PayloadBytes) = .Ok () ↔
      payloadOk (elementCountImpl wordMax (f.global ++ f.extra)) f.width f.payloadBytes := by
    rw [h.global, h.extra, h.width, h.payload, cast_u64_val, wordMax, ← u64_max_eq, ← List.map_append,
      ← hev]
    cases e <;> simp [payloadOk]
  rw [hshape, hgrid, hperm]
  unfold V1File.arraysOk
  cases hA : (!f.global.isEmpty && (elementCountImpl wordMax f.global).isSome &&
      (!f.grid.isEmpty && decide (f.grid.length ≤ f.global.length) && f.grid.all (0 < ·) &&
        decide (f.grid.prod ≤ wordMax)) && isPermutationImpl f.global.length f.perm)
  · simp only [↓reduceIte, Bool.false_and, reduceCtorEq, Bool.false_eq_true]
  · simp only [Bool.true_eq_false, ↓reduceIte]
    rw [hpay]
    simp only [payloadOk] at *
    simp_all


/-! ## `v1_view_check` -/

theorem v1_view_check_eq (sr r : Std.Usize) (sc c : Std.U64) (sw w : Std.Usize) (es gs : Bool)
    (e : Option Std.U64) (b : Std.U64) :
    v1_view_check sr r sc c sw w es gs e b = ok (
      if ¬ (sr.val = r.val ∧ sc.val = c.val ∧ sw.val = w.val) then .Err .TypeOrRank
      else if es = false then .Err .ExtraShape
      else if gs = false then .Err .GlobalShape
      else match e with
        | none => .Err .ExpectedPayload
        | some el => if el.val * w.val ≤ wordMax then
            (if el.val * w.val = b.val then .Ok () else .Err .PayloadSize)
          else .Err .ExpectedPayload) := by
  have hwm : wordMax = 2 ^ 64 - 1 := rfl
  unfold v1_view_check
  by_cases h1 : sr.val = r.val
  swap
  · simp [usize_bne_true h1, h1]
  by_cases h2 : sc.val = c.val
  swap
  · have : (sc != c) = true := by simpa [u64_eq_iff] using h2
    simp [usize_bne_false h1, this, h2]
  by_cases h3 : sw.val = w.val
  swap
  · have : (sc != c) = false := by simpa [u64_eq_iff] using h2
    simp [usize_bne_false h1, this, usize_bne_true h3, h1, h2, h3]
  have hc : (sc != c) = false := by simpa [u64_eq_iff] using h2
  simp only [usize_bne_false h1, hc, usize_bne_false h3, Bool.false_eq_true, ↓reduceIte, h1, h2, h3,
    and_self, not_true_eq_false]
  cases es <;> simp only [Bool.false_eq_true, ↓reduceIte, Bool.true_eq_false]
  cases gs <;> simp only [Bool.false_eq_true, ↓reduceIte, Bool.true_eq_false]
  cases e with
  | none => simp only [bind_ok]
  | some el =>
    have hchk := U64.checked_mul_bv_spec el (UScalar.cast .U64 w)
    rw [u64_max_eq, cast_u64_val] at hchk
    simp only [lift, bind_ok]
    cases h : el.checked_mul (UScalar.cast .U64 w) with
    | none =>
      rw [h] at hchk
      simp only
      rw [ite_not_taken (c := el.val * w.val ≤ wordMax) (by omega)]
    | some bytes =>
      rw [h] at hchk; obtain ⟨hle, hb, _⟩ := hchk
      simp only [u64_eq_iff]
      rw [ite_taken (c := el.val * w.val ≤ wordMax) (by omega)]
      by_cases hbe : bytes.val = b.val
      · rw [ite_taken hbe, ite_taken (c := el.val * w.val = b.val) (by omega)]
      · rw [ite_not_taken hbe, ite_not_taken (c := el.val * w.val = b.val) (by omega)]

/-- `matches_view`'s first test, which it also uses to skip the later verdicts. -/
def viewHead (sr r : Std.Usize) (sc c : Std.U64) (sw w : Std.Usize) : Bool :=
  decide (sr.val = r.val ∧ sc.val = c.val ∧ sw.val = w.val)

/-- `matches_view` computes each verdict only once the preceding checks passed. -/
theorem v1_view_check_short (sr r : Std.Usize) (sc c : Std.U64) (sw w : Std.Usize) (es gs : Bool)
    (e : Option Std.U64) (b : Std.U64) :
    v1_view_check sr r sc c sw w (viewHead sr r sc c sw w && es)
        (viewHead sr r sc c sw w && es && gs)
        (if (viewHead sr r sc c sw w && es && gs) then e else none) b =
      v1_view_check sr r sc c sw w es gs e b := by
  rw [v1_view_check_eq, v1_view_check_eq]
  unfold viewHead
  by_cases h : sr.val = r.val ∧ sc.val = c.val ∧ sw.val = w.val
  · rw [decide_eq_true h]; cases es <;> cases gs <;> simp [h]
  · rw [decide_eq_false h]; simp [h]

/-- `Header::matches_view` after `validate_arrays` accepted the header (the only call, in
`read_mpi_inner`'s `and_then` chain, so `V1File.arraysOk` holds by `arraysOk_final`): the
spatial rank, type code and width, then the `same_extents` verdicts of the extra and global
shapes, each computed only once the preceding checks passed, passed to `v1_view_check` with the
zero-first count of the stored `global ++ extra`,
accept exactly when `V1File.matchesView` holds; a rejection is one of the three
`MetadataMismatch` fields, never the payload size or `SizeLimit`. -/
theorem matchesView_final (f : V1File) (global extra grid perm : Slice Std.U64)
    (width : Std.Usize) (payload code : Std.U64) (vglobal vextra : Slice Std.Usize)
    (vcode : Std.U64) (vwidth : Std.Usize)
    (h : HeaderOf f global extra grid perm width payload) (hcode : f.code = code.val)
    (arrays : f.arraysOk = true) :
    ∃ es gs e d, SchemaKernel.same_extents extra vextra = ok es ∧
      SchemaKernel.same_extents global vglobal = ok gs ∧
      FormatKernel.element_count_u64_two global extra = ok e ∧
      v1_view_check (Slice.len global) (Slice.len vglobal) code vcode width vwidth
        (viewHead (Slice.len global) (Slice.len vglobal) code vcode width vwidth && es)
        (viewHead (Slice.len global) (Slice.len vglobal) code vcode width vwidth && es && gs)
        (if (viewHead (Slice.len global) (Slice.len vglobal) code vcode width vwidth && es && gs)
          then e else none) payload = ok d ∧
      (d = .Ok () ↔ f.matchesView ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val,
        vwidth.val⟩ = true) ∧
      (d = .Ok () ∨ d = .Err .TypeOrRank ∨ d = .Err .ExtraShape ∨ d = .Err .GlobalShape) := by
  obtain ⟨hes, -⟩ := SchemaKernelRefinement.same_extents_iff extra vextra
  obtain ⟨hgs, -⟩ := SchemaKernelRefinement.same_extents_iff global vglobal
  obtain ⟨-, e, he, hev, -⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global extra
  refine ⟨_, _, e, _, hes, hgs, he,
    (v1_view_check_short _ _ _ _ _ _ _ _ _ _).trans (v1_view_check_eq _ _ _ _ _ _ _ _ _ _), ?_⟩
  -- the payload part of `arraysOk`
  have hpay : ∃ count, elementCountImpl wordMax (f.global ++ f.extra) = some count ∧
      count * f.width ≤ wordMax ∧ count * f.width = f.payloadBytes := by
    unfold V1File.arraysOk at arrays
    simp only [Bool.and_eq_true] at arrays
    obtain ⟨-, hany⟩ := arrays
    cases hc : elementCountImpl wordMax (f.global ++ f.extra) with
    | none => rw [hc] at hany; simp at hany
    | some count =>
      rw [hc] at hany
      simp only [Option.any_some, decide_eq_true_eq] at hany
      exact ⟨count, rfl, hany⟩
  obtain ⟨count, hcount, hle, heq⟩ := hpay
  have hel : e.map (·.val) = some count := by
    rw [hev, ← hcount, h.global, h.extra, List.map_append, wordMax, u64_max_eq]
  unfold V1File.matchesView
  simp only [Slice.len_val, h.global, h.extra, hcode, h.width, List.length_map, Slice.length]
  by_cases h1 : global.val.length = vglobal.val.length ∧ code.val = vcode.val ∧ width.val = vwidth.val
  swap
  · rw [ite_taken h1]
    simp only [reduceCtorEq, false_iff, true_or, or_true, and_true]
    simp only [Bool.and_eq_true, decide_eq_true_eq, not_and]
    intro hh; exact absurd hh.1 h1
  rw [ite_not_taken (not_not.2 h1)]
  by_cases h2 : extra.val.map (·.val) = vextra.val.map (·.val)
  swap
  · simp [h2]
  by_cases h3 : global.val.map (·.val) = vglobal.val.map (·.val)
  swap
  · simp [h2, h3]
  cases e with
  | none => simp at hel
  | some el =>
    simp only [Option.map_some, Option.some.injEq] at hel
    subst hel
    have hw : el.val * vwidth.val ≤ wordMax ∧ el.val * vwidth.val = payload.val := by
      rw [← h1.2.2, ← h.width, ← h.payload]; exact ⟨hle, heq⟩
    have hp : payload.val ≤ wordMax := hw.2 ▸ hw.1
    simp [h1, h2, h3, hw, hp]


/-! ## Catalog identity -/

/-- `v1_header_len`'s identity check: `v1_check_identity` mapped to `Invalid("header")`, which
`catalog_header_defect` reports as `Malformed("header")`. -/
def catalogIdentityOf (m : core.result.Result Unit MpiProtocolKernelError)
    (s : SchemaKernel.CommitStateKernel) : Check :=
  match m, s with
  | .Ok (), .Complete => .ok ()
  | _, _ => .error (.malformed .header)

theorem catalog_identity_eq (M : Prop) [Decidable M] (V : ℕ) (s : SchemaKernel.CommitStateKernel) :
    catalogIdentityOf (if ¬ M then .Err .InvalidMagic else if V ≠ 4 then .Err .InvalidVersion
      else .Ok ()) s =
      (require (decide M) (.malformed .header) >>= fun _ =>
        require (V == 4) (.malformed .header) >>= fun _ =>
          require (SchemaKernelRefinement.marker s == .committed) (.malformed .header)) := by
  by_cases hm : M
  · by_cases hv : V = 4
    · subst hv; cases s <;> simp [hm, catalogIdentityOf, SchemaKernelRefinement.marker] <;> rfl
    · simp [hm, hv, catalogIdentityOf, show (V == 4) = false from beq_eq_false_iff_ne.2 hv]; rfl
  · simp [hm, catalogIdentityOf]; rfl

/-- The identity stage of `read_mpi_catalog` (`v1_header_len` on the prefix read at offset 0):
`check_v1_magic_and_version`, then `commit_state` of `read_v1_commit_word`, every defect
`Malformed("header")`, is `V1File.catalog.identity`. -/
theorem catalog_identity_final (pfx : Array Std.U8 96#usize) (size : ℕ)
    (global extra grid perm : List ℕ) :
    ∃ m w s, check_v1_magic_and_version pfx = ok m ∧ read_v1_commit_word pfx = ok w ∧
      SchemaKernel.commit_state w = ok s ∧
      catalogIdentityOf m s = V1File.catalog.identity (v1FileOf pfx size global extra grid perm) := by
  obtain ⟨w, hw, hwv⟩ := MpiProtocolKernelRefinement.read_v1_commit_word_spec pfx
  obtain ⟨s, hs, hm⟩ := SchemaKernelRefinement.commit_state_refines_commitState w
  refine ⟨_, w, s, check_v1_magic_and_version_spec pfx, hw, hs, ?_⟩
  unfold V1File.catalog.identity
  rw [show (v1FileOf pfx size global extra grid perm).magicOk =
      decide ((pfx.val.take 8).map (·.val) = MpiProtocolKernelRefinement.v1Magic) from rfl,
    show (v1FileOf pfx size global extra grid perm).version = wordAt pfx.val 8 from rfl,
    show (v1FileOf pfx size global extra grid perm).commit = wordAt pfx.val 24 from rfl, ← hwv, ← hm]
  exact catalog_identity_eq _ _ s


/-! ## `read_mpi_inner` up to the payload -/

theorem v1_prefix_in_file_eq (fs : Std.U64) : v1_prefix_in_file fs = ok (decide (96 ≤ fs.val)) := by
  have h : V1_PREFIX_BYTES.val = 96 := by unfold V1_PREFIX_BYTES; rfl
  unfold v1_prefix_in_file
  simp only [ge_iff_le, UScalar.le_equiv, h]

theorem v1_header_in_file_eq (hl fs : Std.U64) :
    v1_header_in_file hl fs = ok (decide (hl.val ≤ fs.val)) := by
  unfold v1_header_in_file
  simp only [UScalar.le_equiv]

/-- `matches_view`'s mapping at the model's granularity: its three field mismatches are
`MetadataMismatch`. -/
def viewOf : core.result.Result Unit V1HeaderCheckError → Check
  | .Ok () => .ok ()
  | .Err _ => .error (.failed .metadataMismatch)

theorem parsePrefix_ok (f : V1File) (h : f.parsePrefix = .ok ()) :
    f.magicOk = true ∧ f.version = 4 ∧ f.ranksOk = true ∧ f.lengthOk = true ∧
      f.payloadOffset = f.headerLen ∧ checkType f.code f.width = .ok () := by
  unfold V1File.parsePrefix require at h
  split_ifs at h with h1 h2 h3 h4 h5 <;> simp only [Bind.bind, Except.bind] at h
  all_goals try (simp at h; done)
  all_goals cases hac : acceptCommit f.commit <;> simp only [hac] at h
  all_goals try (simp at h; done)
  exact ⟨h1, by simpa using h2, h3, h4, by simpa using h5, h⟩

theorem scalar_status_supported (sup ret w : Std.U64) (strict : Bool)
    (h : scalar_status sup ret w strict = ok .Supported) : w = sup := by
  unfold scalar_status at h
  split_ifs at h with h1 <;> simp_all

theorem prefixCheckSpec_ok (hl n e g off : ℕ) (a : Bool) (st : StoredScalarStatus)
    (h : prefixCheckSpec hl n e g off a st false = .Ok ()) : st = .Supported := by
  unfold prefixCheckSpec at h
  split_ifs at h <;> cases st <;> simp_all [typeCheckOf]

theorem arrays_check_not_retired (s g p : Bool) (e : Option Std.U64) (w b : Std.U64)
    (d : core.result.Result Unit V1HeaderCheckError) (h : v1_arrays_check s g p e w b = ok d) :
    d ≠ .Err .RetiredScalar := by
  rw [v1_arrays_check_eq, ok.injEq] at h
  subst h
  split_ifs
  · simp
  · cases e with
    | none => simp
    | some el => simp only; split_ifs <;> simp

/-- The `count` little-endian words of `bytes` from `start`: what `decode_inner`'s `read_vec` cuts
from the complete header. -/
def wordsAt (bytes : List Std.U8) (start count : ℕ) : List ℕ :=
  (List.range count).map fun k => wordAt bytes (start + 8 * k)

/-- `read_mpi_inner` from the agreed file size to the payload, per rank (the local observation;
the agreements are 11g's). `v1_prefix_in_file` first; only when it passes is a prefix read. For the
prefix read, `parse_prefix(.., false)` (`parsePrefix_final`); its result is the reader's result
when it rejects. Once it accepts, `decode_inner`'s structural checks pass (header size, exact
length, rank conversions, width conversion, payload offset = header length) and
`v1_header_in_file` gates the complete header read. For a complete header read of
`header_len` bytes that starts with the same prefix, `check_v1_reserved` rejects before any array
is cut. For the arrays that `read_vec` then cuts (premise: each reservation succeeds),
`v1_arrays_check` (`arraysOk_final`), then, once it accepts, `v1_view_check`
(`matchesView_final`), then, once that accepts, `check_payload_tail`, mapped by `header_error` and
`matches_view`, are `V1File.read`. -/
theorem read_local_final (fs : Std.U64) (vglobal vextra : Slice Std.Usize) (vcode : Std.U64)
    (vwidth : Std.Usize) :
    ∃ i, v1_prefix_in_file fs = ok i ∧
      (i = false → ∀ (pfx : Array Std.U8 96#usize) G E GR P, (v1FileOf pfx fs.val G E GR P).read
        ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
          .error (.failed .invalidFile)) ∧
      (i = true → ∀ (pfx : Array Std.U8 96#usize), ∃ fields m w s a sw rw d,
        read_v1_prefix_fields pfx = ok fields ∧ check_v1_magic_and_version pfx = ok m ∧
        read_v1_commit_word pfx = ok w ∧ SchemaKernel.commit_state w = ok s ∧
        SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
        ScalarCodeKernel.scalar_width fields.type_code = ok sw ∧
        FormatKernel.retired_scalar_width fields.type_code = ok rw ∧
        v1_prefix_check fields a (widthU64 sw) (widthU64 rw) false = ok d ∧
        ((identityOf m s).bind (fun _ => checkOf fields.type_code.val d) ≠ .ok () →
          ∀ G E GR P, (v1FileOf pfx fs.val G E GR P).read
            ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
              (identityOf m s).bind (fun _ => checkOf fields.type_code.val d)) ∧
        ((identityOf m s).bind (fun _ => checkOf fields.type_code.val d) = .ok () →
          96 ≤ fields.header_len.val ∧ fields.header_len.val ≤ 1024 * 1024 ∧
          fields.header_len.val = 96 + 8 * (fields.n.val + fields.extra_rank.val +
            fields.grid_rank.val + fields.n.val) ∧
          fields.n.val + fields.extra_rank.val ≤ 1024 ∧ fields.grid_rank.val ≤ fields.n.val ∧
          fields.width.val ≤ Usize.max ∧ fields.payload_offset = fields.header_len ∧
          ∃ hi, v1_header_in_file fields.header_len fs = ok hi ∧
          (hi = false → ∀ G E GR P, (v1FileOf pfx fs.val G E GR P).read
            ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
              .error (.failed .invalidFile)) ∧
          (hi = true → ∀ hdr : List Std.U8, hdr.length = fields.header_len.val →
            hdr.take 96 = pfx.val →
            ∃ r, check_v1_reserved pfx = ok r ∧
            (r = false → ∀ G E GR P, (v1FileOf pfx fs.val G E GR P).read
              ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
                .error (.failed .invalidFile)) ∧
            (r = true → ∀ (global extra grid perm : Slice Std.U64) (width : Std.Usize),
              global.val.map (·.val) = wordsAt hdr 96 fields.n.val →
              extra.val.map (·.val) = wordsAt hdr (96 + 8 * fields.n.val) fields.extra_rank.val →
              grid.val.map (·.val) = wordsAt hdr (96 + 8 * (fields.n.val + fields.extra_rank.val))
                fields.grid_rank.val →
              perm.val.map (·.val) = wordsAt hdr
                (96 + 8 * (fields.n.val + fields.extra_rank.val + fields.grid_rank.val))
                fields.n.val →
              width.val = fields.width.val →
              ∃ sh g p e ar,
                FormatKernel.valid_shape global = ok sh ∧
                SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
                FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
                FormatKernel.element_count_u64_two global extra = ok e ∧
                v1_arrays_check sh (sh && isOk g) (sh && isOk g && p)
                  (if (sh && isOk g && p) then e else none) (UScalar.cast .U64 width)
                  fields.payload_bytes = ok ar ∧
                (ar ≠ .Ok () →
                  (v1FileOf pfx fs.val (global.val.map (·.val)) (extra.val.map (·.val))
                    (grid.val.map (·.val)) (perm.val.map (·.val))).read
                    ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
                    checkOf fields.type_code.val ar) ∧
                (ar = .Ok () → ∃ es gs vw,
                  SchemaKernel.same_extents extra vextra = ok es ∧
                  SchemaKernel.same_extents global vglobal = ok gs ∧
                  v1_view_check (Slice.len global) (Slice.len vglobal) fields.type_code vcode width
                    vwidth
                    (viewHead (Slice.len global) (Slice.len vglobal) fields.type_code vcode width
                      vwidth && es)
                    (viewHead (Slice.len global) (Slice.len vglobal) fields.type_code vcode width
                      vwidth && es && gs)
                    (if (viewHead (Slice.len global) (Slice.len vglobal) fields.type_code vcode
                      width vwidth && es && gs) then e else none) fields.payload_bytes = ok vw ∧
                  vw ≠ .Err .ExpectedPayload ∧
                  (vw ≠ .Ok () →
                    (v1FileOf pfx fs.val (global.val.map (·.val)) (extra.val.map (·.val))
                      (grid.val.map (·.val)) (perm.val.map (·.val))).read
                      ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
                      viewOf vw) ∧
                  (vw = .Ok () → ∃ tl,
                    check_payload_tail fields.payload_offset fields.payload_bytes fs = ok tl ∧
                    (v1FileOf pfx fs.val (global.val.map (·.val)) (extra.val.map (·.val))
                      (grid.val.map (·.val)) (perm.val.map (·.val))).read
                      ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
                      require tl (.failed .invalidFile))))))) := by
  refine ⟨_, v1_prefix_in_file_eq fs, fun h pfx G E GR P => ?_, fun hin pfx => ?_⟩
  · unfold V1File.read
    rw [show (v1FileOf pfx fs.val G E GR P).size = fs.val from rfl, h]
    rfl
  have hin' : 96 ≤ fs.val := of_decide_eq_true hin
  obtain ⟨fields, m, w, s, a, sw, rw, b, st, d, read, hm, hw, hs, ha, hsw, hrw, hb, hst,
    hd, hpc⟩ := parsePrefix_final pfx fs.val [] [] [] []
  obtain ⟨fields', read', hlen, hn, hcode, hwidth, he, ho, hpb, hg⟩ := read_v1_prefix_fields_spec pfx
  rw [read, ok.injEq] at read'; subst read'
  -- `parsePrefix` does not read the arrays
  have hpp : ∀ G E GR P, (v1FileOf pfx fs.val G E GR P).parsePrefix =
      (v1FileOf pfx fs.val [] [] [] []).parsePrefix := fun _ _ _ _ => rfl
  refine ⟨fields, m, w, s, a, sw, rw, d, read, hm, hw, hs, ha, hsw, hrw, hd, fun hne G E GR P => ?_,
    fun hok => ?_⟩
  · unfold V1File.read
    rw [show (v1FileOf pfx fs.val G E GR P).size = fs.val from rfl, decide_eq_true hin',
      hpp G E GR P, ← hpc]
    revert hne
    generalize (identityOf m s).bind (fun _ => checkOf fields.type_code.val d) = pc
    intro hne
    cases pc with
    | error x => rfl
    | ok u => cases u; exact absurd rfl hne
  have hP : (v1FileOf pfx fs.val [] [] [] []).parsePrefix = .ok () := hpc ▸ hok
  obtain ⟨-, -, hranks, hlenOk, hoff, -⟩ := parsePrefix_ok _ hP
  simp only [v1FileOf, V1File.ranksOk, V1File.lengthOk] at hranks hlenOk hoff
  have hranks' := of_decide_eq_true hranks
  have hlenOk' := of_decide_eq_true hlenOk
  -- the type is supported, so the width fits `usize`
  have hdok : d = .Ok () := by
    have := hok
    unfold identityOf at this
    cases m with
    | Err _ => cases this
    | Ok u =>
      cases u
      simp only at this
      cases hs' : acceptOf s <;> simp only [hs', Except.bind] at this
      · cases this
      · cases d with
        | Ok u => cases u; rfl
        | Err x => cases this
  rw [v1_prefix_check_eq fields _ _ _ false st hst, ok.injEq] at hd
  have hsup := prefixCheckSpec_ok _ _ _ _ _ _ _ (hd ▸ hdok)
  have hwv : fields.width = widthU64 sw := scalar_status_supported _ _ _ _ (hsup ▸ hst)
  have hwmax : fields.width.val ≤ Usize.max := by
    rw [hwv, ScalarStatusRefinement.widthU64_val]
    cases sw with
    | none => simp [ScalarStatusRefinement.tableWidth]
    | some x => simpa [ScalarStatusRefinement.tableWidth] using usize_val_le_max x
  have hoff' : fields.payload_offset = fields.header_len := by
    rw [u64_eq_iff, ho, hlen]; exact hoff
  refine ⟨by omega, by omega, by omega, by omega, by omega, hwmax, hoff', _,
    v1_header_in_file_eq fields.header_len fs, fun hh G E GR P => ?_, fun hh => ?_⟩
  · unfold V1File.read
    rw [show (v1FileOf pfx fs.val G E GR P).size = fs.val from rfl, decide_eq_true hin', hpp, hP,
      show (v1FileOf pfx fs.val G E GR P).headerLen = fields.header_len.val by
        simp only [v1FileOf, hlen]]
    rw [decide_eq_false (by simpa using hh)]
    rfl
  -- after the complete header read: `V1File.read` from the reserved word on
  have hrest : ∀ G E GR P, (v1FileOf pfx fs.val G E GR P).read
      ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ = (do
        require (decide (wordAt pfx.val 88 = 0)) (.failed .invalidFile)
        require (v1FileOf pfx fs.val G E GR P).arraysOk (.failed .invalidFile)
        require ((v1FileOf pfx fs.val G E GR P).matchesView
          ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩)
          (.failed .metadataMismatch)
        require (decide (fields.payload_offset.val + fields.payload_bytes.val = fs.val))
          (.failed .invalidFile) : Check) := by
    intro G E GR P
    unfold V1File.read
    rw [show (v1FileOf pfx fs.val G E GR P).size = fs.val from rfl, decide_eq_true hin', hpp, hP,
      show (v1FileOf pfx fs.val G E GR P).headerLen = fields.header_len.val by
        simp only [v1FileOf, hlen], hh]
    simp only [require_true]
    rw [show (v1FileOf pfx fs.val G E GR P).payloadOffset = fields.payload_offset.val by
        simp only [v1FileOf, ho],
      show (v1FileOf pfx fs.val G E GR P).payloadBytes = fields.payload_bytes.val by
        simp only [v1FileOf, hpb],
      show (v1FileOf pfx fs.val G E GR P).reservedOk = decide (wordAt pfx.val 88 = 0) from rfl]
    generalize decide (wordAt pfx.val 88 = 0) = R
    generalize (v1FileOf pfx fs.val G E GR P).arraysOk = A
    generalize (v1FileOf pfx fs.val G E GR P).matchesView _ = M
    generalize decide (fields.payload_offset.val + fields.payload_bytes.val = fs.val) = T
    cases R <;> cases A <;> cases M <;> cases T <;> rfl
  intro hdr _ _
  refine ⟨_, check_v1_reserved_spec pfx, fun hr G E GR P => ?_, fun hr => ?_⟩
  · rw [hrest, hr]; rfl
  intro global extra grid perm width _ _ _ _ hwd
  set f := v1FileOf pfx fs.val (global.val.map (·.val)) (extra.val.map (·.val))
    (grid.val.map (·.val)) (perm.val.map (·.val)) with hf
  have hH : HeaderOf f global extra grid perm width fields.payload_bytes :=
    ⟨rfl, rfl, rfl, rfl, by simp only [hf, v1FileOf, hwd, hwidth],
      by simp only [hf, v1FileOf, hpb]⟩
  obtain ⟨sh, g, p, e, ar, hsh, hgr, hp, he', har, harr⟩ :=
    arraysOk_final f global extra grid perm width fields.payload_bytes hH
  refine ⟨sh, g, p, e, ar, hsh, hgr, hp, he', har, fun hne => ?_, fun hok' => ?_⟩
  · have hA : f.arraysOk = false := Bool.eq_false_iff.2 fun h => hne (harr.2 h)
    rw [hrest, hr, hA]
    have hnr := arrays_check_not_retired _ _ _ _ _ _ _ har
    cases ar with
    | Ok u => cases u; exact absurd rfl hne
    | Err x =>
      cases x <;> first | exact absurd rfl hnr | rfl
  have hA : f.arraysOk = true := harr.1 hok'
  obtain ⟨es, gs, e2, vw, hes, hgs, he2, hvw, hiff, hk⟩ :=
    matchesView_final f global extra grid perm width fields.payload_bytes fields.type_code
      vglobal vextra vcode vwidth hH (by simp only [hf, v1FileOf, hcode]) hA
  rw [he', ok.injEq] at he2; subst he2
  refine ⟨es, gs, vw, hes, hgs, hvw, by rcases hk with h | h | h | h <;> rw [h] <;> simp,
    fun hvne => ?_, fun hvok => ?_⟩
  · have hM : f.matchesView ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val,
        vwidth.val⟩ = false := Bool.eq_false_iff.2 fun h => hvne (hiff.2 h)
    rw [hrest, hr, hA, hM]
    cases vw with
    | Ok u => cases u; exact absurd rfl hvne
    | Err x => rfl
  refine ⟨_, check_payload_tail_spec _ _ _, ?_⟩
  rw [hrest, hr, hA, hiff.1 hvok]
  rfl


/-! ## `read_mpi_catalog` up to the metadata -/

theorem v1_catalog_size_eq (native : Std.I64) (h : 0 ≤ native.val) :
    ∃ o, v1_catalog_size native = ok o ∧
      o.map (·.val) = if native.val.toNat ≤ Usize.max then some native.val.toNat else none := by
  have hlt := native.hBounds
  have hle : native.val ≤ UScalar.max .U64 := by scalar_tac
  obtain ⟨c, hc, hcv⟩ := wp_spec_to_exists (IScalar.hcast_inBounds_spec .U64 native ⟨h, hle⟩)
  unfold v1_catalog_size
  have hneg : ¬ native < 0#i64 := by simp [IScalar.lt_equiv]; omega
  simp only [hneg, ↓reduceIte, hc, bind_ok]
  rw [show lift (UScalar.cast .U64 core.num.Usize.MAX) = ok (UScalar.cast .U64 core.num.Usize.MAX)
    from rfl, bind_ok]
  by_cases hm : native.val.toNat ≤ Usize.max
  · have hng : ¬ c > UScalar.cast .U64 core.num.Usize.MAX := by
      simp only [gt_iff_lt, UScalar.lt_equiv, cast_u64_usize_max, not_lt]; omega
    simp only [hng, ↓reduceIte, lift, bind_ok, hm]
    refine ⟨_, rfl, ?_⟩
    simp only [Option.map_some, Option.some.injEq, UScalar.cast_val_eq]
    exact (mod_usize_pow _ (by omega)).trans (by omega)
  · have hg : c > UScalar.cast .U64 core.num.Usize.MAX := by
      simp only [gt_iff_lt, UScalar.lt_equiv, cast_u64_usize_max]; omega
    simp [hg, hm]

/-- `Result::is_err` of the overflow variant, which `validate_catalog_arrays` passes apart. -/
def isOverflow : core.result.Result Unit SchemaKernel.WriterGridError → Bool
  | .Err .Overflow => true
  | _ => false

theorem v1_catalog_arrays_check_eq (gl : Std.Usize) (sh go gk p : Bool) (e : Option Std.U64)
    (w b : Std.U64) :
    v1_catalog_arrays_check gl sh go gk p e w b = ok (
      if go then .Err .GridOverflow else match e with
      | none => .Err .PayloadElements
      | some el => if gl.val ≠ 0 ∧ sh = false then .Err .PayloadElements
        else if (sh && p && gk && payloadOk (some el.val) w.val b.val) then .Ok ()
        else .Err .HeaderMetadata) := by
  have hwm : wordMax = 2 ^ 64 - 1 := rfl
  unfold v1_catalog_arrays_check
  cases go <;> simp only [↓reduceIte, Bool.false_eq_true]
  cases e with
  | none => rfl
  | some el =>
    simp only
    have hchk := U64.checked_mul_bv_spec el w
    rw [u64_max_eq] at hchk
    by_cases hgl : gl.val = 0
    · have : (gl != 0#usize) = false := by simp [usize_eq_iff, hgl]
      simp only [this, Bool.false_eq_true, ↓reduceIte, hgl, ne_eq, not_true_eq_false,
        false_and, lift, bind_ok]
      cases h : el.checked_mul w with
      | none =>
        rw [h] at hchk
        have hn : ¬ (el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val) := by omega
        cases sh <;> cases p <;> cases gk <;> simp [payloadOk, hn]
      | some bytes =>
        rw [h] at hchk; obtain ⟨hle, hb, _⟩ := hchk
        by_cases hbe : bytes.val = b.val
        · have hy : el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val := by omega
          have hbw : b.val ≤ wordMax := hy.2 ▸ hy.1
          cases sh <;> cases p <;> cases gk <;> simp [payloadOk, hy, u64_eq_iff, hbe, hbw]
        · have hn : ¬ (el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val) := by omega
          cases sh <;> cases p <;> cases gk <;> simp [payloadOk, hn, hbe]
    · have : (gl != 0#usize) = true := by simp [hgl]
      simp only [this, ↓reduceIte, hgl, ne_eq, not_false_eq_true, true_and, lift, bind_ok]
      cases sh
      · simp
      cases h : el.checked_mul w with
      | none =>
        rw [h] at hchk
        have hn : ¬ (el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val) := by omega
        cases p <;> cases gk <;> simp [payloadOk, hn]
      | some bytes =>
        rw [h] at hchk; obtain ⟨hle, hb, _⟩ := hchk
        by_cases hbe : bytes.val = b.val
        · have hy : el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val := by omega
          have hbw : b.val ≤ wordMax := hy.2 ▸ hy.1
          cases p <;> cases gk <;> simp [payloadOk, hy, u64_eq_iff, hbe, hbw]
        · have hn : ¬ (el.val * w.val ≤ wordMax ∧ el.val * w.val = b.val) := by omega
          cases p <;> cases gk <;> simp [payloadOk, hn, hbe]


/-- `validate_catalog_arrays` computes the permutation verdict only once the shape and the grid
passed. -/
theorem v1_catalog_arrays_check_short (gl : Std.Usize) (sh go gk p : Bool) (e : Option Std.U64)
    (w b : Std.U64) :
    v1_catalog_arrays_check gl sh go gk (sh && gk && p) e w b =
      v1_catalog_arrays_check gl sh go gk p e w b := by
  rw [v1_catalog_arrays_check_eq, v1_catalog_arrays_check_eq]
  cases sh <;> cases gk <;> cases p <;> simp

/-- `catalog_header_defect` after `v1_check_defect`: the exact public catalog error of each
decision defect. -/
def catalogDefectOf (code : ℕ) : V1HeaderCheckError → HeaderError
  | .RankBound | .HeaderDimensions | .HeaderLength => .malformed .headerBounds
  | .TypeDescriptor => .malformed .type
  | .RetiredScalar => .unsupportedScalar code
  | .PayloadOffset => .malformed .tail
  | .GridOverflow => .malformed .grid
  | .PayloadElements => .malformed .shape
  | _ => .malformed .shapeGridPermutation

def catalogCheckOf (code : ℕ) : core.result.Result Unit V1HeaderCheckError → Check
  | .Ok () => .ok ()
  | .Err e => .error (catalogDefectOf code e)

/-- `v1_header_len`'s mapping of `v1_declared_header_len` through `catalog_header_defect`. -/
def declaredOf : core.result.Result Std.Usize MpiProtocolKernelError → Check
  | .Ok _ => .ok ()
  | .Err .InvalidHeader => .error (.malformed .header)
  | .Err _ => .error (.malformed .headerBounds)

/-- The array checks at the end of `V1File.catalog`, as the model writes them. -/
def catalogArrays (f : V1File) : Check :=
  let gridOverflow := (checkedPrefixProduct wordMax 1 f.grid).isNone
  let gridInvalid := f.grid.isEmpty ∨ f.grid.length > f.global.length ∨ 0 ∈ f.grid
  let globalProduct := elementCountImpl wordMax f.global
  let payloadProduct := elementCountImpl wordMax (f.global ++ f.extra)
  let payloadElements := payloadProduct.isNone
  let globalOverflow := !f.global.isEmpty ∧ 0 ∉ f.global ∧ globalProduct.isNone
  let payloadMatches := payloadProduct.any fun count =>
    decide (count * f.width ≤ wordMax ∧ count * f.width = f.payloadBytes)
  if gridOverflow then throw (.malformed .grid)
  else if payloadElements ∨ globalOverflow then throw (.malformed .shape)
  else if (f.global.isEmpty ∨ globalProduct.isNone ∨
      !isPermutationImpl f.global.length f.perm ∨ gridInvalid ∨ !payloadMatches) then
    throw (.malformed .shapeGridPermutation)
  else pure ()

/-- `Header::validate_catalog_arrays`: the verdicts of `arraysOk_final`, with the writer-grid
overflow apart, the permutation verdict computed only once the shape and the grid passed, and the
spatial rank, passed to `v1_catalog_arrays_check` and mapped by
`catalog_header_defect`, are the array checks of `V1File.catalog` with their public errors and
precedence. -/
theorem catalog_arrays_eq (f : V1File) (global extra grid perm : Slice Std.U64)
    (width : Std.Usize) (payload : Std.U64) (code : ℕ)
    (h : HeaderOf f global extra grid perm width payload) :
    ∃ sh g p e ac, FormatKernel.valid_shape global = ok sh ∧
      SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
      FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
      FormatKernel.element_count_u64_two global extra = ok e ∧
      v1_catalog_arrays_check (Slice.len global) sh (isOverflow g) (isOk g) (sh && isOk g && p) e
        (UScalar.cast .U64 width) payload = ok ac ∧
      catalogCheckOf code ac = catalogArrays f := by
  obtain ⟨sh, hs⟩ : ∃ s, FormatKernel.valid_shape global = ok s := by
    obtain ⟨v, hv, -⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
    exact ⟨v, hv⟩
  have hsv := (FormatKernelRefinement.valid_shape_refines_spec global sh).1 hs
  obtain ⟨g, hg, hover, hinv, hgok⟩ :=
    SchemaKernelRefinement.check_writer_grid_refines_both_backends grid (Slice.len global)
  obtain ⟨-, e, he, hev, -⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global extra
  refine ⟨sh, g, _, e, _, hs, hg, FormatKernelRefinement.is_permutation_refines_spec perm _, he,
    (v1_catalog_arrays_check_short _ _ _ _ _ _ _ _).trans (v1_catalog_arrays_check_eq _ _ _ _ _ _ _ _),
    ?_⟩
  have hwm : U64.max = wordMax := by rw [u64_max_eq]; rfl
  have hG := h.global; have hE := h.extra; have hGR := h.grid; have hP := h.perm
  have hW := h.width; have hB := h.payload
  have hgo : isOverflow g = (checkedPrefixProduct wordMax 1 f.grid).isNone := by
    rw [hGR, ← hwm]
    cases g with
    | Ok u =>
      cases u
      have hn : checkedPrefixProduct U64.max 1 (grid.val.map (·.val)) ≠ none :=
        fun hn => absurd (hover.2 hn) (by simp)
      cases hc : checkedPrefixProduct U64.max 1 (grid.val.map (·.val))
      · exact absurd hc hn
      · rfl
    | Err x =>
      cases x
      · simp [isOverflow, hover.1 rfl]
      · have := (hinv.1 rfl).1
        cases hc : checkedPrefixProduct U64.max 1 (grid.val.map (·.val))
        · rw [hc] at this; cases this
        · rfl
  have hshape : sh = (!f.global.isEmpty && (elementCountImpl wordMax f.global).isSome) := by
    have hz := elementCountImpl_refines_spec (cap := U64.max) u64_max_pos (global.val.map (·.val))
    unfold ZeroFirstCheckedProductSpec at hz
    rw [hG, Bool.eq_iff_iff, hsv]
    simp only [ne_eq, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
      List.map_eq_nil_iff, Option.isSome_iff_exists, wordMax, ← u64_max_eq, hz]
    unfold ZeroFirstCheckedProductSpec
    constructor <;> rintro ⟨h1, n, h2⟩ <;> exact ⟨h1, n, h2.symm⟩
  have hgrid : isOverflow g = false → (isOk g = !(f.grid.isEmpty || decide (f.grid.length > f.global.length) ||
      decide (0 ∈ f.grid))) := by
    intro hno
    cases g with
    | Ok u =>
      cases u
      obtain ⟨h1, h2, h3, -⟩ := hgok.1 rfl
      rw [hGR, hG]
      simp only [isOk, List.isEmpty_eq_false_iff, Bool.not_or, Bool.true_eq, Bool.and_eq_true,
        Bool.not_eq_true', decide_eq_false_iff_not,
        List.length_map, gt_iff_lt, not_lt, List.mem_map, not_exists, not_and]
      refine ⟨⟨by simpa using h1, by simpa [Slice.length] using h2⟩, fun x hx h0 => ?_⟩
      have := h3 x.val (List.mem_map_of_mem hx); omega
    | Err x =>
      cases x
      · simp [isOverflow] at hno
      · obtain ⟨-, hbad⟩ := hinv.1 rfl
        rw [hGR, hG]
        simp only [isOk, Bool.false_eq, Bool.not_eq_false', Bool.or_eq_true, List.isEmpty_iff,
          List.map_eq_nil_iff, decide_eq_true_eq, List.length_map, gt_iff_lt, List.mem_map]
        by_contra hc
        simp only [not_or, not_lt, not_exists, not_and] at hc
        exact hbad ⟨hc.1.1, by simpa [Slice.length] using hc.1.2,
          fun v hv => by
            obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hv
            exact Nat.pos_of_ne_zero (hc.2 x hx)⟩
  have hperm : isPermutationImpl (Slice.len global).val (perm.val.map (·.val)) =
      isPermutationImpl f.global.length f.perm := by
    rw [hP, hG]; simp
  have hel : e.map (·.val) = elementCountImpl wordMax (f.global ++ f.extra) := by
    rw [hev, hG, hE, List.map_append, hwm]
  have hlen : (Slice.len global).val = f.global.length := by rw [hG]; simp
  have hempty : f.global.isEmpty = decide ((Slice.len global).val = 0) := by
    rw [hlen]; cases f.global <;> simp
  have hGP : (elementCountImpl wordMax f.global).isNone = (!f.global.isEmpty && !sh) := by
    rw [hshape]
    cases hg0 : f.global with
    | nil => simp [elementCountImpl, checkedPrefixProduct]
    | cons x xs => cases elementCountImpl wordMax (x :: xs) <;> simp
  have hz0 : 0 ∈ f.global → sh = true := by
    intro hz; rw [hshape]; simp [elementCountImpl, hz]
    intro h0; rw [h0] at hz; simp at hz
  have hpm : ∀ el : Std.U64, (some el.val).any (fun count =>
      decide (count * f.width ≤ wordMax ∧ count * f.width = f.payloadBytes)) =
      payloadOk (some el.val) (UScalar.cast .U64 width).val payload.val := by
    intro el; rw [hW, hB, cast_u64_val]; rfl
  unfold catalogArrays
  simp only [hgo.symm, ← hel, hGP, hperm.symm, hempty]
  cases hgo' : isOverflow g
  · have hgk := hgrid hgo'
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases e with
    | none => simp [catalogCheckOf, catalogDefectOf]; rfl
    | some el =>
      simp only [Option.map_some, Option.isNone_some, Bool.false_eq_true, false_or, hpm]
      by_cases hl0 : (Slice.len global).val = 0
      · have hgk' : isOk g = !(f.grid.isEmpty || decide (f.grid.length > f.global.length) ||
            decide (0 ∈ f.grid)) := by rw [hgk]
        have : sh = false := by
          rw [hshape]; simp [hempty, hl0]
        simp only [hl0, decide_true, Bool.not_true, Bool.false_and, Bool.false_eq_true, false_and,
          ↓reduceIte, ne_eq, not_true_eq_false, true_or, this]
        simp [catalogCheckOf, catalogDefectOf]; rfl
      · cases hsh : sh
        · have hz : 0 ∉ f.global := fun hz => by simp [hz0 hz] at hsh
          simp only [hl0, decide_false, Bool.not_false, Bool.not_false, Bool.and_self,
            ne_eq, not_false_eq_true, and_self, ↓reduceIte, hz]
          simp [catalogCheckOf, catalogDefectOf]; rfl
        · simp only [hl0, decide_false, Bool.not_false, Bool.not_true, Bool.and_false,
            Bool.false_eq_true, and_false, ↓reduceIte, ne_eq, not_false_eq_true, true_and,
            false_or, Bool.true_and]
          have hgi : (f.grid.isEmpty = true ∨ f.grid.length > f.global.length ∨ 0 ∈ f.grid) ↔
              isOk g = false := by
            rw [hgk]; simp only [Bool.not_or, Bool.and_eq_false_iff, Bool.not_eq_false',
              List.isEmpty_iff, decide_eq_true_eq, gt_iff_lt]
            constructor
            · rintro (h | h | h)
              · exact Or.inl (Or.inl h)
              · exact Or.inl (Or.inr h)
              · exact Or.inr h
            · rintro ((h | h) | h)
              · exact Or.inl h
              · exact Or.inr (Or.inl h)
              · exact Or.inr (Or.inr h)
          simp only [hgi]
          cases isPermutationImpl (Slice.len global).val (perm.val.map (·.val)) <;> cases isOk g <;> cases payloadOk (some el.val) (UScalar.cast .U64 width).val
            payload.val <;> simp [catalogCheckOf, catalogDefectOf] <;> rfl
  · simp [catalogCheckOf, catalogDefectOf]; rfl


/-- The catalog-mode decision after the identity check, with `catalog_header_defect`'s errors. -/
theorem catalogCheckOf_prefix (hl n e g off code : ℕ) (a : Bool) (st : StoredScalarStatus)
    (hle : hl ≤ 1024 * 1024) :
    catalogCheckOf code (prefixCheckSpec hl n e g off a st true) =
      (do
        require (ranksSpec a n e g true) (.malformed .headerBounds)
        require (decide (hl = 96 + 8 * (n + e + g + n))) (.malformed .headerBounds)
        match (match statusOfKernel st with
          | .supported => .ok ()
          | .retired => .error (.unsupportedScalar code)
          | .unknown => .error (.failed .invalidFile) : Check) with
        | .ok () => pure ()
        | .error (.unsupportedScalar c) => throw (.unsupportedScalar c)
        | .error _ => throw (.malformed .type)
        require (off == hl) (.malformed .tail) : Check) := by
  unfold prefixCheckSpec
  cases ranksSpec a n e g true
  · rfl
  by_cases hlen : hl = 96 + 8 * (n + e + g + n)
  · rw [decide_eq_true hlen, ite_not_taken (not_not.2 ⟨hlen, hle⟩)]
    simp only [Bool.true_eq_false, ↓reduceIte]
    by_cases hoff : off = hl
    · subst hoff; cases st <;> simp [typeCheckOf, statusOfKernel, catalogCheckOf, catalogDefectOf] <;> rfl
    · cases st <;> simp [typeCheckOf, statusOfKernel, catalogCheckOf, catalogDefectOf, hoff,
        show (off == hl) = false from beq_eq_false_iff_ne.2 hoff] <;> rfl
  · rw [decide_eq_false hlen, ite_taken (show ¬ (hl = 96 + 8 * (n + e + g + n) ∧ hl ≤ 1024 * 1024)
      from fun h => hlen h.1)]; rfl

/-- `V1File.catalog` after the declared header length. -/
def catalogRest (f : V1File) : Check := do
  require (decide (f.rank + f.extraRank ≤ 1024 ∧ f.gridRank ≤ 1024 ∧ f.rank ≠ 0 ∧ f.gridRank ≠ 0))
    (.malformed .headerBounds)
  require (decide (f.headerLen = 96 + 8 * (f.rank + f.extraRank + f.gridRank + f.rank)))
    (.malformed .headerBounds)
  match checkType f.code f.width with
    | .ok () => pure ()
    | .error (.unsupportedScalar code) => throw (.unsupportedScalar code)
    | .error _ => throw (.malformed .type)
  require (f.payloadOffset == f.headerLen) (.malformed .tail)
  require f.reservedOk (.malformed .tail)
  require (decide (f.payloadOffset + f.payloadBytes = f.size)) (.malformed .tail)
  catalogArrays f

theorem catalog_eq (f : V1File) : f.catalog = (do
    require (decide (f.size ≤ f.usizeMax)) (.malformed .size)
    require (decide (96 ≤ f.size)) (.malformed .header)
    V1File.catalog.identity f
    require (decide (f.headerLen ≤ f.usizeMax)) (.malformed .header)
    require (decide (96 ≤ f.headerLen ∧ f.headerLen ≤ 1024 * 1024 ∧ f.headerLen ≤ f.size))
      (.malformed .headerBounds)
    catalogRest f) := rfl

/-- The type branch of `checkType` from the kernel status. -/
def typeOf (code : ℕ) (st : StoredScalarStatus) : Check :=
  match statusOfKernel st with
  | .supported => .ok ()
  | .retired => .error (.unsupportedScalar code)
  | .unknown => .error (.failed .invalidFile)

/-- `decode_inner(.., Some(size))` after the declared length: `parse_prefix(.., true)`'s decision
(`v1_prefix_check`), then the reserved word and the payload end, then the arrays. -/
theorem catalogRest_eq (f : V1File) (n e g hl off bytes code w size : ℕ) (rs : Bool)
    (st : StoredScalarStatus) (hn : f.rank = n) (he : f.extraRank = e) (hg : f.gridRank = g)
    (hhl : f.headerLen = hl) (hc : f.code = code) (hw : f.width = w) (ho : f.payloadOffset = off)
    (hb : f.payloadBytes = bytes) (hr : f.reservedOk = rs) (hs : f.size = size)
    (hct : checkType code w = typeOf code st) (hle : hl ≤ 1024 * 1024) :
    catalogRest f = (catalogCheckOf code (prefixCheckSpec hl n e g off (decide (n + e ≤ 1024)) st
      true)).bind (fun _ => do
        require rs (.malformed .tail)
        require (decide (off + bytes = size)) (.malformed .tail)
        catalogArrays f) := by
  unfold catalogRest
  rw [hn, he, hg, hhl, hc, hw, ho, hb, hr, hs, hct]
  have hR : ranksSpec (decide (n + e ≤ 1024)) n e g true =
      decide (n + e ≤ 1024 ∧ g ≤ 1024 ∧ n ≠ 0 ∧ g ≠ 0) := by
    simp only [ranksSpec, ↓reduceIte]
    apply Bool.eq_iff_iff.2; simp only [Bool.and_eq_true, decide_eq_true_eq]; tauto
  unfold prefixCheckSpec
  rw [hR]
  by_cases h1 : n + e ≤ 1024 ∧ g ≤ 1024 ∧ n ≠ 0 ∧ g ≠ 0
  · rw [decide_eq_true h1]
    simp only [Bool.true_eq_false, ↓reduceIte, require_true]
    by_cases h2 : hl = 96 + 8 * (n + e + g + n)
    · rw [ite_not_taken (not_not.2 ⟨h2, hle⟩), decide_eq_true h2]
      by_cases h3 : off = hl
      · subst h3
        cases st <;> simp [typeOf, typeCheckOf, statusOfKernel, catalogCheckOf] <;> rfl
      · cases st <;> simp [typeOf, typeCheckOf, statusOfKernel, catalogCheckOf, catalogDefectOf, h3,
          show (off == hl) = false from beq_eq_false_iff_ne.2 h3] <;> rfl
    · rw [ite_taken (show ¬ (hl = 96 + 8 * (n + e + g + n) ∧ hl ≤ 1024 * 1024) from
        fun h => h2 h.1), decide_eq_false h2]
      rfl
  · rw [decide_eq_false h1]
    rfl

/-- A supported status needs a table width: the scalar type `ScalarType::decode` finds. -/
theorem scalar_status_supported_width (sw : Option Std.Usize) (ret w : Std.U64) (strict : Bool)
    (h : scalar_status (widthU64 sw) ret w strict = ok .Supported) :
    ∃ x, sw = some x ∧ w.val = x.val := by
  have hw := scalar_status_supported _ _ _ _ h
  cases sw with
  | none =>
    have h0 : widthU64 none = 0#u64 := by
      rw [u64_eq_iff, ScalarStatusRefinement.widthU64_val]; rfl
    rw [h0] at h
    unfold scalar_status at h
    simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
    split_ifs at h <;> simp only [ok.injEq, reduceCtorEq] at h
  | some x =>
    refine ⟨x, rfl, ?_⟩
    rw [hw, ScalarStatusRefinement.widthU64_val]; rfl

/-- `read_mpi_catalog` from the native file size to the metadata, per rank (the local
observation; the agreements are 11g's). `v1_catalog_size` (premise: `MPI_File_get_size` reports a
non-negative size), then `v1_prefix_in_file`; only when both pass is a prefix read. For the prefix
read, `v1_header_len` (`catalog_identity_final` and `v1_declared_header_len`); once it accepts, its
length `hl` is the declared header length, in bounds. For a complete header read of `hl` bytes that
starts with the same prefix, `decode_inner(.., Some(size))`: `parse_prefix(.., true)`
(`v1_prefix_check` in catalog mode; its identity check repeats the accepted one), then
`check_v1_reserved` and `check_payload_tail`, then, for the arrays that `read_vec` cuts (premise:
each reservation succeeds), `validate_catalog_arrays` (`catalog_arrays_eq`). Mapped by
`catalog_header_defect`, every stage is `V1File.catalog` with its exact public error. -/
theorem catalog_local_final (native : Std.I64) (hnat : 0 ≤ native.val) :
    ∃ o, v1_catalog_size native = ok o ∧
      (o = none → ∀ (pfx : Array Std.U8 96#usize) G E GR P,
        (v1FileOf pfx native.val.toNat G E GR P).catalog = .error (.malformed .size)) ∧
      (∀ sz, o = some sz → sz.val = native.val.toNat ∧
        ∃ i, v1_prefix_in_file (UScalar.cast .U64 sz) = ok i ∧
        (i = false → ∀ (pfx : Array Std.U8 96#usize) G E GR P,
          (v1FileOf pfx native.val.toNat G E GR P).catalog = .error (.malformed .header)) ∧
        (i = true → ∀ (pfx : Array Std.U8 96#usize), ∃ fields m w s r,
          read_v1_prefix_fields pfx = ok fields ∧ check_v1_magic_and_version pfx = ok m ∧
          read_v1_commit_word pfx = ok w ∧ SchemaKernel.commit_state w = ok s ∧
          v1_declared_header_len fields.header_len (UScalar.cast .U64 sz) = ok r ∧
          (∀ x, r = .Err x → x = .InvalidHeader ∨ x = .InvalidHeaderLength) ∧
          ((catalogIdentityOf m s).bind (fun _ => declaredOf r) ≠ .ok () →
            ∀ G E GR P, (v1FileOf pfx native.val.toNat G E GR P).catalog =
              (catalogIdentityOf m s).bind (fun _ => declaredOf r)) ∧
          ((catalogIdentityOf m s).bind (fun _ => declaredOf r) = .ok () →
            ∃ hl, r = .Ok hl ∧ hl.val = fields.header_len.val ∧ 96 ≤ hl.val ∧
              hl.val ≤ 1024 * 1024 ∧ hl.val ≤ sz.val ∧
            ∀ hdr : List Std.U8, hdr.length = hl.val → hdr.take 96 = pfx.val →
            ∃ a sw rw d, SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
              ScalarCodeKernel.scalar_width fields.type_code = ok sw ∧
              FormatKernel.retired_scalar_width fields.type_code = ok rw ∧
              v1_prefix_check fields a (widthU64 sw) (widthU64 rw) true = ok d ∧
              (catalogCheckOf fields.type_code.val d ≠ .ok () →
                ∀ G E GR P, (v1FileOf pfx native.val.toNat G E GR P).catalog =
                  catalogCheckOf fields.type_code.val d) ∧
              (catalogCheckOf fields.type_code.val d = .ok () →
                hl.val = 96 + 8 * (fields.n.val + fields.extra_rank.val +
                  fields.grid_rank.val + fields.n.val) ∧
                fields.n.val + fields.extra_rank.val ≤ 1024 ∧ fields.grid_rank.val ≤ 1024 ∧
                (∃ x, sw = some x ∧ fields.width.val = x.val) ∧
                ∃ rs tl, check_v1_reserved pfx = ok rs ∧
                  check_payload_tail fields.payload_offset fields.payload_bytes
                    (UScalar.cast .U64 sz) = ok tl ∧
                  ((rs && tl) = false → ∀ G E GR P,
                    (v1FileOf pfx native.val.toNat G E GR P).catalog = .error (.malformed .tail)) ∧
                  ((rs && tl) = true → ∀ (global extra grid perm : Slice Std.U64)
                    (width : Std.Usize),
                    global.val.map (·.val) = wordsAt hdr 96 fields.n.val →
                    extra.val.map (·.val) = wordsAt hdr (96 + 8 * fields.n.val)
                      fields.extra_rank.val →
                    grid.val.map (·.val) = wordsAt hdr
                      (96 + 8 * (fields.n.val + fields.extra_rank.val)) fields.grid_rank.val →
                    perm.val.map (·.val) = wordsAt hdr
                      (96 + 8 * (fields.n.val + fields.extra_rank.val + fields.grid_rank.val))
                      fields.n.val →
                    width.val = fields.width.val →
                    ∃ sh g p e ac, FormatKernel.valid_shape global = ok sh ∧
                      SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
                      FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
                      FormatKernel.element_count_u64_two global extra = ok e ∧
                      v1_catalog_arrays_check (Slice.len global) sh (isOverflow g) (isOk g)
                        (sh && isOk g && p) e (UScalar.cast .U64 width) fields.payload_bytes =
                        ok ac ∧
                      catalogCheckOf fields.type_code.val ac =
                        (v1FileOf pfx native.val.toNat (global.val.map (·.val))
                          (extra.val.map (·.val)) (grid.val.map (·.val))
                          (perm.val.map (·.val))).catalog))))) := by
  obtain ⟨o, ho, hov⟩ := v1_catalog_size_eq native hnat
  have hsz : ∀ pfx G E GR P, (v1FileOf pfx native.val.toNat G E GR P).size = native.val.toNat :=
    fun _ _ _ _ _ => rfl
  have hum : ∀ pfx G E GR P, (v1FileOf pfx native.val.toNat G E GR P).usizeMax = Usize.max :=
    fun _ _ _ _ _ => rfl
  refine ⟨o, ho, fun hn pfx G E GR P => ?_, fun sz hs => ?_⟩
  · subst hn
    have hgt : ¬ native.val.toNat ≤ Usize.max := by
      intro h; simp [h] at hov
    rw [catalog_eq, hsz, hum, decide_eq_false hgt]; rfl
  subst hs
  have hszv : sz.val = native.val.toNat := by
    have hm : native.val.toNat ≤ Usize.max := by
      by_contra h; simp [h] at hov
    simp only [hm, ↓reduceIte, Option.map_some, Option.some.injEq] at hov; exact hov
  have hfit : native.val.toNat ≤ Usize.max := hszv ▸ usize_val_le_max sz
  have hcs : (UScalar.cast .U64 sz).val = native.val.toNat := by rw [cast_u64_val, hszv]
  refine ⟨hszv, _, v1_prefix_in_file_eq _, fun hi pfx G E GR P => ?_, fun hi pfx => ?_⟩
  · rw [hcs] at hi
    rw [catalog_eq, hsz, hum, decide_eq_true hfit, decide_eq_false (by simpa using hi)]; rfl
  rw [hcs] at hi
  have hi' : 96 ≤ native.val.toNat := of_decide_eq_true hi
  obtain ⟨m, w, s, hm, hw, hs, hid⟩ := catalog_identity_final pfx native.val.toNat [] [] [] []
  obtain ⟨fields, read, hlen, hn, hcode, hwidth, he, ho', hpb, hg⟩ := read_v1_prefix_fields_spec pfx
  obtain ⟨r, hr, hrv⟩ := MpiProtocolKernelRefinement.v1_declared_header_len_spec fields.header_len
    (UScalar.cast .U64 sz)
  unfold MpiProtocolKernelRefinement.v1DeclaredSpec at hrv
  rw [hcs] at hrv
  have hidG : ∀ G E GR P, V1File.catalog.identity (v1FileOf pfx native.val.toNat G E GR P) =
      catalogIdentityOf m s := fun _ _ _ _ => hid.symm
  have hFhl : ∀ G E GR P, (v1FileOf pfx native.val.toNat G E GR P).headerLen =
      fields.header_len.val := fun _ _ _ _ => by simp only [v1FileOf, hlen]
  -- the stages up to the declared header length
  have hpre : ∀ G E GR P, (v1FileOf pfx native.val.toNat G E GR P).catalog =
      ((catalogIdentityOf m s).bind (fun _ => declaredOf r)).bind (fun _ =>
        catalogRest (v1FileOf pfx native.val.toNat G E GR P)) := by
    intro G E GR P
    rw [catalog_eq, hsz, hum, decide_eq_true hfit, decide_eq_true hi', hidG, hFhl]
    generalize catalogRest (v1FileOf pfx native.val.toNat G E GR P) = rest
    simp only [require_true]
    cases (catalogIdentityOf m s) with
    | error x => rfl
    | ok u =>
      cases u
      by_cases h1 : Usize.max < fields.header_len.val
      · rw [ite_taken h1] at hrv
        cases r with
        | Ok _ => cases hrv
        | Err x =>
          simp only [resultVal, core.result.Result.Err.injEq] at hrv; subst hrv
          rw [decide_eq_false (by omega)]; rfl
      rw [ite_not_taken h1] at hrv
      rw [decide_eq_true (by omega)]
      by_cases h2 : fields.header_len.val < 96 ∨ 1024 * 1024 < fields.header_len.val ∨
          native.val.toNat < fields.header_len.val
      · rw [ite_taken h2] at hrv
        cases r with
        | Ok _ => cases hrv
        | Err x =>
          simp only [resultVal, core.result.Result.Err.injEq] at hrv; subst hrv
          rw [decide_eq_false (show ¬ (96 ≤ fields.header_len.val ∧
            fields.header_len.val ≤ 1024 * 1024 ∧ fields.header_len.val ≤ native.val.toNat)
            by omega)]; rfl
      · rw [ite_not_taken h2] at hrv
        cases r with
        | Err _ => cases hrv
        | Ok _ =>
          rw [decide_eq_true (show 96 ≤ fields.header_len.val ∧
            fields.header_len.val ≤ 1024 * 1024 ∧ fields.header_len.val ≤ native.val.toNat
            by omega)]; rfl
  refine ⟨fields, m, w, s, r, read, hm, hw, hs, hr, fun x hx => ?_, fun hne G E GR P => ?_,
    fun hok => ?_⟩
  · subst hx
    split_ifs at hrv <;> simp_all [resultVal]
  · rw [hpre]
    revert hne
    generalize (catalogIdentityOf m s).bind (fun _ => declaredOf r) = pc
    intro hne
    cases pc with
    | error x => rfl
    | ok u => cases u; exact absurd rfl hne
  -- the declared length is in bounds, and it is the length `v1_declared_header_len` returns
  have hdecl : declaredOf r = .ok () := by
    cases hc : catalogIdentityOf m s with
    | error x => rw [hc] at hok; cases hok
    | ok u => rw [hc] at hok; exact hok
  have hb : ∃ hl, r = .Ok hl ∧ hl.val = fields.header_len.val ∧ 96 ≤ fields.header_len.val ∧
      fields.header_len.val ≤ 1024 * 1024 ∧ fields.header_len.val ≤ native.val.toNat := by
    split_ifs at hrv with h1 h2
    · cases r with
      | Ok _ => cases hrv
      | Err x => simp only [resultVal, core.result.Result.Err.injEq] at hrv; subst hrv; cases hdecl
    · cases r with
      | Ok _ => cases hrv
      | Err x => simp only [resultVal, core.result.Result.Err.injEq] at hrv; subst hrv; cases hdecl
    · cases r with
      | Err _ => cases hrv
      | Ok hl =>
        simp only [resultVal, core.result.Result.Ok.injEq] at hrv
        exact ⟨hl, rfl, hrv, by omega⟩
  obtain ⟨hl, hrl, hlv, hb⟩ := hb
  refine ⟨hl, hrl, hlv, by omega, by omega, by omega, fun hdr _ _ => ?_⟩
  obtain ⟨sw, rw, st, hsw, hrw, hst, htype⟩ :=
    ScalarStatusRefinement.checkType_mpiV1_final fields.type_code fields.width
  have ha := (SchemaKernelRefinement.combined_rank_in_range_iff fields.n fields.extra_rank).2.1
  have hd := v1_prefix_check_eq fields (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) _ _
    true st hst
  have hrest : ∀ G E GR P, catalogRest (v1FileOf pfx native.val.toNat G E GR P) =
      (catalogCheckOf fields.type_code.val (prefixCheckSpec fields.header_len.val fields.n.val
        fields.extra_rank.val fields.grid_rank.val fields.payload_offset.val
        (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) st true)).bind (fun _ => do
          require (decide (wordAt pfx.val 88 = 0)) (.malformed .tail)
          require (decide (fields.payload_offset.val + fields.payload_bytes.val =
            native.val.toNat)) (.malformed .tail)
          catalogArrays (v1FileOf pfx native.val.toNat G E GR P)) :=
    fun G E GR P => catalogRest_eq _ _ _ _ _ _ _ _ _ _ _ st (by simp only [v1FileOf, hn])
      (by simp only [v1FileOf, he]) (by simp only [v1FileOf, hg]) (hFhl G E GR P)
      (by simp only [v1FileOf, hcode]) (by simp only [v1FileOf, hwidth])
      (by simp only [v1FileOf, ho']) (by simp only [v1FileOf, hpb]) rfl (hsz pfx G E GR P)
      htype.2 hb.2.1
  have hpost : ∀ G E GR P, (v1FileOf pfx native.val.toNat G E GR P).catalog =
      (catalogCheckOf fields.type_code.val (prefixCheckSpec fields.header_len.val fields.n.val
        fields.extra_rank.val fields.grid_rank.val fields.payload_offset.val
        (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) st true)).bind (fun _ => do
          require (decide (wordAt pfx.val 88 = 0)) (.malformed .tail)
          require (decide (fields.payload_offset.val + fields.payload_bytes.val =
            native.val.toNat)) (.malformed .tail)
          catalogArrays (v1FileOf pfx native.val.toNat G E GR P)) := by
    intro G E GR P
    rw [hpre, hok, hrest]
    generalize catalogCheckOf fields.type_code.val _ = c
    generalize catalogArrays (v1FileOf pfx native.val.toNat G E GR P) = arr
    rfl
  refine ⟨_, sw, rw, _, ha, hsw, hrw, hd, fun hne G E GR P => ?_, fun hok2 => ?_⟩
  · rw [hpost]
    revert hne
    generalize catalogCheckOf fields.type_code.val (prefixCheckSpec fields.header_len.val
      fields.n.val fields.extra_rank.val fields.grid_rank.val fields.payload_offset.val
      (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) st true) = pc
    intro hne
    cases pc with
    | error x => rfl
    | ok u => cases u; exact absurd rfl hne
  -- the prefix passed in catalog mode
  have hpass : prefixCheckSpec fields.header_len.val fields.n.val fields.extra_rank.val
      fields.grid_rank.val fields.payload_offset.val
      (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) st true = .Ok () := by
    revert hok2
    generalize prefixCheckSpec fields.header_len.val fields.n.val fields.extra_rank.val
      fields.grid_rank.val fields.payload_offset.val
      (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) st true = x
    cases x with
    | Ok u => intro; cases u; rfl
    | Err e => intro h; cases h
  have hranks : ranksSpec (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) fields.n.val
      fields.extra_rank.val fields.grid_rank.val true = true := by
    by_contra hc
    rw [(prefixCheckSpec_rankBound _ _ _ _ _ _ _ _).2 (by simpa using hc)] at hpass; cases hpass
  have hlenOk : fields.header_len.val = 96 + 8 * (fields.n.val + fields.extra_rank.val +
      fields.grid_rank.val + fields.n.val) := by
    by_contra hc
    rw [(prefixCheckSpec_headerLength _ _ _ _ _ _ _ _ hranks).2 (fun h => hc h.1)] at hpass
    cases hpass
  have hrk : fields.n.val + fields.extra_rank.val ≤ 1024 ∧ fields.grid_rank.val ≤ 1024 := by
    simp only [ranksSpec, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hranks
    exact ⟨hranks.1, hranks.2.2.1⟩
  have hsup : st = .Supported := by
    unfold prefixCheckSpec at hpass
    rw [hranks, ite_not_taken (not_not.2 ⟨hlenOk, hb.2.1⟩)] at hpass
    cases st
    · rfl
    · simp only [Bool.true_eq_false, ↓reduceIte, typeCheckOf] at hpass; cases hpass
    · simp only [Bool.true_eq_false, ↓reduceIte, typeCheckOf] at hpass; cases hpass
  have hpass' : catalogCheckOf fields.type_code.val (prefixCheckSpec fields.header_len.val
      fields.n.val fields.extra_rank.val fields.grid_rank.val fields.payload_offset.val
      (decide (fields.n.val + fields.extra_rank.val ≤ 1024)) st true) = .ok () := by
    rw [hpass]; rfl
  refine ⟨hlv.trans hlenOk, hrk.1, hrk.2, scalar_status_supported_width _ _ _ _ (hsup ▸ hst), _, _,
    check_v1_reserved_spec pfx, check_payload_tail_spec _ _ _, fun hrt G E GR P => ?_,
    fun hrt => ?_⟩
  · rw [hpost, hpass']
    simp only [hcs] at hrt
    generalize catalogArrays (v1FileOf pfx native.val.toNat G E GR P) = arr
    revert hrt
    cases decide (wordAt pfx.val 88 = 0) <;>
      cases decide (fields.payload_offset.val + fields.payload_bytes.val = native.val.toNat) <;>
      intro hrt <;> first | rfl | cases hrt
  intro global extra grid perm width _ _ _ _ hwd
  set f := v1FileOf pfx native.val.toNat (global.val.map (·.val)) (extra.val.map (·.val))
    (grid.val.map (·.val)) (perm.val.map (·.val)) with hf
  have hH : HeaderOf f global extra grid perm width fields.payload_bytes :=
    ⟨rfl, rfl, rfl, rfl, by simp only [hf, v1FileOf, hwd, hwidth],
      by simp only [hf, v1FileOf, hpb]⟩
  obtain ⟨sh, g, p, e, ac, hsh, hgr, hp, he', hac, hceq⟩ :=
    catalog_arrays_eq f global extra grid perm width fields.payload_bytes fields.type_code.val hH
  refine ⟨sh, g, p, e, ac, hsh, hgr, hp, he', hac, ?_⟩
  rw [hceq, hpost, hpass']
  simp only [Bool.and_eq_true] at hrt
  rw [show decide (wordAt pfx.val 88 = 0) = true by
      exact hrt.1,
    show decide (fields.payload_offset.val + fields.payload_bytes.val = native.val.toNat) = true by
      have := hrt.2; rwa [hcs] at this]
  generalize catalogArrays f = arr
  rfl

end PencilSpec.Impl.Io.V1HeaderRefinement
