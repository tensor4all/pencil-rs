import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.RefinementCommon

/-!
# Refinement of `mpi_protocol_kernel::scalar_status`

The four I/O scalar-check sites (`named_mpi::check_record`, `chunked::parse`,
`mpi_io::Header::parse_prefix`, `hdf5_io::read_schema_metadata`) route through the extracted
`scalar_status` kernel. Its two width arguments are the 0-sentinel widths from the extracted
`scalar_code_kernel::scalar_width` and `format_kernel::retired_scalar_width` tables
(`format::scalar_table_widths`). `statusOfKernel` reads its classification as the
`Spec.Io.IoPersistence.ScalarStatus` of `Algorithm.Io.IoFormat.scalarStatusImpl`; the finals below
state the kernel statuses and the per-entry model outcomes.
-/

namespace PencilSpec.Impl.Io.ScalarStatusRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Io.HeaderDecisions
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon

/-- The 0-sentinel table width of an extracted table lookup (`format::scalar_table_widths`). -/
def tableWidth (o : Option Std.Usize) : ℕ := (o.map (·.val)).getD 0

private lemma tableWidth_lt (o : Option Std.Usize) : tableWidth o < 2 ^ 64 := by
  cases o with
  | none => simp [tableWidth]
  | some x => simpa [tableWidth] using usize_lt_two_pow_64 x

def widthU64 (o : Option Std.Usize) : Std.U64 :=
  UScalar.ofNatCore (tableWidth o) (tableWidth_lt o)

lemma widthU64_val (o : Option Std.Usize) : (widthU64 o).val = tableWidth o :=
  UScalar.ofNatCore_val_eq _

/-- The `Spec.Io.IoPersistence` status a kernel classification stands for. -/
def statusOfKernel : StoredScalarStatus → ScalarStatus
  | .Supported => .supported
  | .Retired => .retired
  | .Unknown => .unknown

/-- The `Spec.Io.IoPersistence` status an optional named-record scalar stands for. -/
def statusOf : Option NamedRecordScalar → ScalarStatus
  | some .Supported => .supported
  | some .Retired => .retired
  | none => .unknown

/-- The named-record status mapping around the kernel. -/
def namedScalarOf : StoredScalarStatus → Option NamedRecordScalar
  | .Supported => some .Supported
  | .Retired => some .Retired
  | .Unknown => none

theorem statusOf_namedScalarOf (s : StoredScalarStatus) :
    statusOf (namedScalarOf s) = statusOfKernel s := by
  cases s <;> rfl

private lemma supported_lookup_ne_zero (code x : ℕ) (h : supported.lookup code = some x) :
    x ≠ 0 := by
  simp only [supported, List.lookup] at h
  repeat (split at h <;> simp_all)

private lemma retired_lookup_ne_zero (code x : ℕ) (h : retired.lookup code = some x) :
    x ≠ 0 := by
  simp only [retired, List.lookup] at h
  repeat (split at h <;> simp_all)

private lemma scalar_status_eval (sw rw width : Std.U64) (strict : Bool) (a b : ℕ)
    (ha : sw.val = a) (hb : rw.val = b) :
    scalar_status sw rw width strict =
      ok (if a ≠ 0 ∧ width.val = a then .Supported
          else if b ≠ 0 ∧ (!strict || width.val = b) then .Retired
          else .Unknown) := by
  have hzero : (0#u64).val = 0 := rfl
  unfold scalar_status
  by_cases hsa : a = 0
  · have hsw : (sw != 0#u64) = false := u64_bne_false (by rw [ha, hsa]; exact hzero)
    simp only [hsw, Bool.false_eq_true, ↓reduceIte]
    by_cases hsb : b = 0
    · have hrw : (rw != 0#u64) = false := u64_bne_false (by rw [hb, hsb]; exact hzero)
      simp [hsa, hsb, hrw]
    · have hrw : (rw != 0#u64) = true := u64_bne_true (by rw [hb]; simp [hzero]; omega)
      simp only [hrw, ↓reduceIte]
      by_cases hs : strict <;> by_cases hw : width.val = b <;>
        simp [hsa, hsb, hs, hw, hb, u64_eq_iff]
  · have hsw : (sw != 0#u64) = true := u64_bne_true (by rw [ha]; simp [hzero]; omega)
    simp only [hsw, ↓reduceIte]
    by_cases hw : width.val = a
    · have hweq : width = sw := (u64_eq_iff _ _).2 (by rw [ha, hw])
      simp [hweq, ha, hsa]
    · have hwne : width ≠ sw := fun h => hw ((u64_eq_iff _ _).1 h ▸ by rw [ha])
      simp only [hwne, ↓reduceIte]
      by_cases hsb : b = 0
      · have hrw : (rw != 0#u64) = false := u64_bne_false (by rw [hb, hsb]; exact hzero)
        simp [hsa, hw, hsb, hrw]
      · have hrw : (rw != 0#u64) = true := u64_bne_true (by rw [hb]; simp [hzero]; omega)
        simp only [hrw, ↓reduceIte]
        by_cases hwb : width.val = b
        · have hba : ¬ b = a := by omega
          by_cases hs : strict <;> simp [hsa, hsb, hs, hwb, hb, hba, u64_eq_iff]
        · by_cases hs : strict <;> simp [hsa, hw, hsb, hs, hwb, hb]

/-- `scalar_status` against the extracted width tables: `strict` classifies named MPI records
(retired widths must match), otherwise the flat readers (`chunked`, `mpiV1`, `parallelHdf5`,
which share `scalarStatusImpl`). -/
theorem scalar_status_refines_tables (code swidth rwidth width : Std.U64) (strict : Bool)
    (ws wr : Option Std.Usize)
    (hws : ws.map (·.val) = supported.lookup code.val)
    (hwr : wr.map (·.val) = retired.lookup code.val)
    (hsw : swidth.val = tableWidth ws) (hrw : rwidth.val = tableWidth wr) :
    ∃ s, scalar_status swidth rwidth width strict = ok s ∧
      statusOfKernel s =
        if strict then scalarStatusImpl .namedMpi code.val width.val
        else scalarStatusImpl .chunked code.val width.val := by
  have hsw' : swidth.val = (supported.lookup code.val).getD 0 := by
    cases ws with
    | none => rw [show supported.lookup code.val = none from hws.symm]; simpa [tableWidth] using hsw
    | some w =>
      rw [show supported.lookup code.val = some w.val from hws.symm]
      simpa [tableWidth] using hsw
  have hrw' : rwidth.val = (retired.lookup code.val).getD 0 := by
    cases wr with
    | none => rw [show retired.lookup code.val = none from hwr.symm]; simpa [tableWidth] using hrw
    | some r =>
      rw [show retired.lookup code.val = some r.val from hwr.symm]
      simpa [tableWidth] using hrw
  cases hsup : supported.lookup code.val with
  | none =>
    have ha0 : swidth.val = 0 := by simpa [hsup] using hsw'
    cases hret : retired.lookup code.val with
    | none =>
      have hb0 : rwidth.val = 0 := by simpa [hret] using hrw'
      refine ⟨.Unknown, ?_, ?_⟩
      · rw [scalar_status_eval swidth rwidth width strict 0 0 ha0 hb0]; simp
      · unfold scalarStatusImpl; simp [hsup, hret, statusOfKernel]
    | some y =>
      have hy0 : y ≠ 0 := retired_lookup_ne_zero _ _ hret
      have hb : rwidth.val = y := by simpa [hret] using hrw'
      cases strict with
      | false =>
        refine ⟨.Retired, ?_, ?_⟩
        · rw [scalar_status_eval swidth rwidth width false 0 y ha0 hb]; simp [hy0]
        · unfold scalarStatusImpl; simp [hsup, hret, statusOfKernel]
      | true =>
        by_cases hw : width.val = y
        · refine ⟨.Retired, ?_, ?_⟩
          · rw [scalar_status_eval swidth rwidth width true 0 y ha0 hb]; simp [hy0, hw]
          · unfold scalarStatusImpl; simp [hsup, hret, statusOfKernel, hw]
        · refine ⟨.Unknown, ?_, ?_⟩
          · rw [scalar_status_eval swidth rwidth width true 0 y ha0 hb]; simp [hy0, hw]
          · unfold scalarStatusImpl; simp [hsup, hret, statusOfKernel, hw]
  | some x =>
    have hx0 : x ≠ 0 := supported_lookup_ne_zero _ _ hsup
    have ha : swidth.val = x := by simpa [hsup] using hsw'
    by_cases hw : width.val = x
    · refine ⟨.Supported, ?_, ?_⟩
      · rw [scalar_status_eval swidth rwidth width strict x ((retired.lookup code.val).getD 0) ha hrw']
        simp [hx0, hw]
      · unfold scalarStatusImpl; simp [hsup, statusOfKernel, hw]
    · cases hret : retired.lookup code.val with
      | none =>
        have hb0 : rwidth.val = 0 := by simpa [hret] using hrw'
        refine ⟨.Unknown, ?_, ?_⟩
        · rw [scalar_status_eval swidth rwidth width strict x 0 ha hb0]; simp [hx0, hw]
        · unfold scalarStatusImpl
          simp [hsup, hret, statusOfKernel, Ne.symm hw]
      | some y =>
        have hy0 : y ≠ 0 := retired_lookup_ne_zero _ _ hret
        have hb : rwidth.val = y := by simpa [hret] using hrw'
        cases strict with
        | false =>
          refine ⟨.Retired, ?_, ?_⟩
          · rw [scalar_status_eval swidth rwidth width false x y ha hb]; simp [hx0, hw, hy0]
          · unfold scalarStatusImpl
            simp [hsup, hret, statusOfKernel, Ne.symm hw]
        | true =>
          by_cases hwy : width.val = y
          · refine ⟨.Retired, ?_, ?_⟩
            · rw [scalar_status_eval swidth rwidth width true x y ha hb]
              simp [hx0, hy0, hwy]; omega
            · have hxy : x ≠ y := by omega
              unfold scalarStatusImpl
              simp [hsup, hret, statusOfKernel, hwy, hxy]
          · refine ⟨.Unknown, ?_, ?_⟩
            · rw [scalar_status_eval swidth rwidth width true x y ha hb]
              simp [hx0, hw, hy0, hwy]
            · unfold scalarStatusImpl
              simp [hsup, hret, statusOfKernel, Ne.symm hw, hwy]

private lemma scalarStatusImpl_nonNamed (fmt : Format) (h : fmt ≠ .namedMpi) (code width : ℕ) :
    scalarStatusImpl fmt code width = scalarStatusImpl .chunked code width := by
  unfold scalarStatusImpl
  by_cases hs : supported.lookup code = some width
  · simp [hs]
  · simp only [hs, ↓reduceIte]
    cases hr : retired.lookup code with
    | none => rfl
    | some historical => simp [h]

/-- Obtain the extracted table widths and the kernel status for one stored scalar code/width. -/
private theorem scalar_status_final_core (code width : Std.U64) (strict : Bool) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width strict = ok s ∧
      statusOfKernel s =
        if strict then scalarStatusImpl .namedMpi code.val width.val
        else scalarStatusImpl .chunked code.val width.val := by
  obtain ⟨w, r, hw, hr, hwv, hrv, -⟩ :=
    PencilSpec.Impl.Io.FormatKernelRefinement.scalar_tables_refines_public.1 code
  obtain ⟨s, hk, hs⟩ := scalar_status_refines_tables code (widthU64 w) (widthU64 r) width strict
    w r hwv hrv (widthU64_val w) (widthU64_val r)
  exact ⟨w, r, s, hw, hr, hk, hs⟩

/-- The kernel status for `chunked::parse` is `scalarStatusImpl .chunked`, through the
`scalar_width` and `retired_scalar_width` tables. -/
theorem scalarStatusImpl_chunked_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .chunked code.val width.val := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalar_status_final_core code width false
  exact ⟨w, r, s, hw, hr, hk, by simpa using hs⟩

/-- The kernel status for `mpi_io::Header::parse_prefix` is `scalarStatusImpl .mpiV1`. -/
theorem scalarStatusImpl_mpiV1_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .mpiV1 code.val width.val := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalar_status_final_core code width false
  refine ⟨w, r, s, hw, hr, hk, ?_⟩
  rw [scalarStatusImpl_nonNamed .mpiV1 (by decide) code.val width.val]
  simpa using hs

/-- The kernel status for `hdf5_io::read_leaf_metadata` (the catalog branch of
`read_schema_metadata`, on every version) is `scalarStatusImpl .parallelHdf5`. -/
theorem scalarStatusImpl_parallelHdf5_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .parallelHdf5 code.val width.val := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalar_status_final_core code width false
  refine ⟨w, r, s, hw, hr, hk, ?_⟩
  rw [scalarStatusImpl_nonNamed .parallelHdf5 (by decide) code.val width.val]
  simpa using hs

/-- The kernel status for `named_mpi::check_record` is `scalarStatusImpl .namedMpi`, with the
`usize` width widened to the `u64` the kernel takes. -/
theorem scalarStatusImpl_namedMpi_final (code : Std.U64) (width : Std.Usize) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) (UScalar.cast .U64 width) true = ok s ∧
      statusOfKernel s = scalarStatusImpl .namedMpi code.val width.val := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ :=
    scalar_status_final_core code (UScalar.cast .U64 width) true
  refine ⟨w, r, s, hw, hr, hk, ?_⟩
  rw [cast_u64_val width] at hs
  simpa using hs

/-- The named-record status mapping of the kernel: `named_mpi::check_record`'s
`Option<NamedRecordScalar>` carries `statusOfKernel`. -/
theorem namedScalarOf_status (code : Std.U64) (width : Std.Usize) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) (UScalar.cast .U64 width) true = ok s ∧
      statusOf (namedScalarOf s) = scalarStatusImpl .namedMpi code.val width.val := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalarStatusImpl_namedMpi_final code width
  exact ⟨w, r, s, hw, hr, hk, by rw [statusOf_namedScalarOf]; exact hs⟩

/-- `PencilSpec.Algorithm.Io.HeaderDecisions.checkType` for `chunked::parse` from the kernel status. -/
theorem checkType_chunked_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .chunked code.val width.val ∧
      PencilSpec.Algorithm.Io.HeaderDecisions.checkType code.val width.val =
        (match statusOfKernel s with
         | .supported => Except.ok ()
         | .retired => Except.error (.unsupportedScalar code.val)
         | .unknown => Except.error (.failed .invalidFile)) := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalarStatusImpl_chunked_final code width
  refine ⟨w, r, s, hw, hr, hk, hs, ?_⟩
  rw [checkType_eq .chunked (by decide),
    ← scalarStatus_refines_spec .chunked code.val width.val, ← hs]
  cases statusOfKernel s <;> rfl

/-- `PencilSpec.Algorithm.Io.HeaderDecisions.checkType` for `mpi_io::Header::parse_prefix` from the kernel status. -/
theorem checkType_mpiV1_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .mpiV1 code.val width.val ∧
      PencilSpec.Algorithm.Io.HeaderDecisions.checkType code.val width.val =
        (match statusOfKernel s with
         | .supported => Except.ok ()
         | .retired => Except.error (.unsupportedScalar code.val)
         | .unknown => Except.error (.failed .invalidFile)) := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalarStatusImpl_mpiV1_final code width
  refine ⟨w, r, s, hw, hr, hk, hs, ?_⟩
  rw [checkType_eq .mpiV1 (by decide),
    ← scalarStatus_refines_spec .mpiV1 code.val width.val, ← hs]
  cases statusOfKernel s <;> rfl

/-- `IoFormat.catalogScalarOutcome .chunked` from the kernel status. -/
theorem catalogScalarOutcome_chunked_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .chunked code.val width.val ∧
      ∀ valid : Bool, catalogScalarOutcome .chunked code.val width.val valid =
        (match statusOfKernel s with
         | .supported => .accept
         | .retired => .unsupportedScalar
         | .unknown => .invalidFile) := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalarStatusImpl_chunked_final code width
  refine ⟨w, r, s, hw, hr, hk, hs, fun valid => ?_⟩
  unfold catalogScalarOutcome
  rw [ite_eq_right (by simp), CatalogKind.format, ← hs]
  cases statusOfKernel s <;> rfl

/-- `IoFormat.catalogScalarOutcome .mpiV1` from the kernel status. -/
theorem catalogScalarOutcome_mpiV1_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .mpiV1 code.val width.val ∧
      ∀ valid : Bool, catalogScalarOutcome .mpiV1 code.val width.val valid =
        (match statusOfKernel s with
         | .supported => .accept
         | .retired => .unsupportedScalar
         | .unknown => .malformedType) := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalarStatusImpl_mpiV1_final code width
  refine ⟨w, r, s, hw, hr, hk, hs, fun valid => ?_⟩
  unfold catalogScalarOutcome
  rw [ite_eq_right (by simp), CatalogKind.format, ← hs]
  cases statusOfKernel s <;> rfl

/-- `IoFormat.catalogScalarOutcome` on the named MPI kinds from the kernel status. -/
theorem catalogScalarOutcome_namedMpi_final (code : Std.U64) (width : Std.Usize) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) (UScalar.cast .U64 width) true = ok s ∧
      statusOfKernel s = scalarStatusImpl .namedMpi code.val width.val ∧
      ∀ kind, (kind = .namedMpiPath ∨ kind = .namedMpiSession) → ∀ valid : Bool,
        catalogScalarOutcome kind code.val width.val valid =
          (if valid then
            match statusOfKernel s with
            | .supported => .accept
            | .retired => .unsupportedScalar
            | .unknown => .invalidTail
          else .invalidTail) := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalarStatusImpl_namedMpi_final code width
  refine ⟨w, r, s, hw, hr, hk, hs, ?_⟩
  intro kind hkind valid
  have hfmt : kind.format = .namedMpi := by
    rcases hkind with rfl | rfl <;> rfl
  unfold catalogScalarOutcome
  rw [hfmt]
  cases valid with
  | true =>
    have hc : ¬ ((kind = .namedMpiPath ∨ kind = .namedMpiSession) ∧ true = false) := by simp
    rw [ite_eq_right hc, ← hs]
    simp only [↓reduceIte]
    rcases hkind with rfl | rfl <;> cases statusOfKernel s <;> rfl
  | false =>
    have hc : (kind = .namedMpiPath ∨ kind = .namedMpiSession) ∧ false = false := ⟨hkind, rfl⟩
    rw [ite_eq_left hc]
    simp

/-- `IoFormat.catalogScalarOutcome` on the parallel HDF5 kinds from the kernel status, on the
version-4 domain (`scalarStatusImpl` models HDF5's v4 branch): `read_schema_metadata`'s catalog
branch returns `UnsupportedScalar` for `Retired` only when the version attribute is current, and
fails scalar or metadata agreement (`CollectivePrecondition`) for `Unknown`. -/
theorem catalogScalarOutcome_parallelHdf5_final (code width : Std.U64) :
    ∃ w r s,
      PencilSpec.Impl.ScalarCodeKernel.scalar_width code = ok w ∧
      PencilSpec.Impl.FormatKernel.retired_scalar_width code = ok r ∧
      scalar_status (widthU64 w) (widthU64 r) width false = ok s ∧
      statusOfKernel s = scalarStatusImpl .parallelHdf5 code.val width.val ∧
      ∀ kind, (kind = .parallelHdf5 ∨ kind = .hdf5Session) → ∀ valid : Bool,
        catalogScalarOutcome kind code.val width.val valid =
          match statusOfKernel s with
          | .supported => .accept
          | .retired => .unsupportedScalar
          | .unknown => .collectivePrecondition := by
  obtain ⟨w, r, s, hw, hr, hk, hs⟩ := scalarStatusImpl_parallelHdf5_final code width
  refine ⟨w, r, s, hw, hr, hk, hs, ?_⟩
  intro kind hkind valid
  have hfmt : kind.format = .parallelHdf5 := by
    rcases hkind with rfl | rfl <;> rfl
  unfold catalogScalarOutcome
  have hc : ¬ ((kind = .namedMpiPath ∨ kind = .namedMpiSession) ∧ valid = false) := by
    rintro ⟨h, -⟩
    rcases hkind with rfl | rfl <;> simp_all
  rw [ite_eq_right hc, hfmt, ← hs]
  rcases hkind with rfl | rfl <;> cases statusOfKernel s <;> rfl

end PencilSpec.Impl.Io.ScalarStatusRefinement
