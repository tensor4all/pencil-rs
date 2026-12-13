# Scalar narrowing for 0.1.0 (#238, part S1)

## Scope

This record covers the scalar-narrowing part of issue #238 on top of `dev`
`58604ce`. Workspace licensing, the `RELEASING.md` gate, and publication are out
of scope and belong to a separate change.

## Public API and compatibility changes

- **`pencil-array`**: `SupportedScalar` is sealed to `i32`, `i64`, `f32`, `f64`,
  `Complex32`, and `Complex64`; `OrderedScalar` stays limited to `i32`, `i64`,
  `f32`, and `f64`, so `global_min` and `global_max` keep no complex overload.
  `PencilArray<T>` and `ManyPencilArray<T>` remain generic over `T` with the
  unchanged `Copy + Equivalence` / `TruthValue` bounds, so `PencilArray<u8>` and
  the #224 empty-rank `Vec<u8>` Alltoallv transpose case keep working.
- **`pencil-io`**: `IoElement` covers the same six types, and `ScalarType`
  loses `I8`, `U8`, `I16`, `U16`, `U32`, and `U64`. `IoError` gains
  `UnsupportedScalar { code: u64 }`. The remaining `ScalarType` variants carry
  their on-disk codes as discriminants, so a Rust cast such as
  `ScalarType::I32 as u64` changes from 4 to 5; `ScalarType::code()` and the
  stored codes do not change.

## Design choices

- **Fixed v4 type codes stay fixed.** `ScalarType` now carries explicit
  discriminants equal to the on-disk codes (`i32 = 5`, `i64 = 7`, `f32 = 9`,
  `f64 = 10`, `Complex32 = 11`, `Complex64 = 12`), so `catalog.rs` derives the
  code from the variant instead of indexing a dense `code - 1` table, and
  `format::code` names each code once. `IoElement::CODE`/`WIDTH` come from that
  shared table through the `const fn` `format::table_width`, so a table row and
  its implementation cannot disagree.
- **Retired codes are reported, not renumbered.** Codes `1, 2, 3, 4, 6, 8` stay
  unused forever and are recognised by `format::is_retired_scalar_code`. Every
  metadata-carrying reader maps them to `IoError::UnsupportedScalar { code }`
  instead of a malformed or mismatched-file error: the v1 and PNCHUNK4 headers
  through `V1HeaderDefect::UnsupportedScalar`, `named_mpi` through a
  `STATUS_UNSUPPORTED_SCALAR` scan status whose low 32 bits carry the code, and
  the two HDF5 backends after the agreed `pencil_io_type` attribute read. All of
  these paths return before payload transfer, so caller destinations stay
  unchanged. The codes are v4 codes, so every reader checks the format version
  first and a non-v4 header that happens to carry one of these values stays a
  version mismatch.
- **A retired record invalidates its named container.** `named_mpi` scanning
  refuses the whole container when a committed record that is valid apart from
  its scalar states a retired code with that scalar's historical width, so
  reading any name, the catalog, or the session reports the code rather than
  `NotFound` or `InvalidTail`. An uncommitted or otherwise malformed retired
  record stays a damaged tail: the committed prefix remains readable and only
  the strict catalog reports `InvalidTail`. A container mixing readable and
  newly unsupported records is therefore rejected as a whole, which is the
  honest report: this version cannot interpret the stream after that record.
- **Header attributes are `u64` by format, not by trait.** The serial backend
  keeps one `attribute_datatype()` (`H5T_STD_U64LE`) for
  `write_attribute`/`read_attribute`, and the parallel backend gained
  `ffi::header_attribute_type_matches` for the same six-attribute check. Neither
  consults the payload scalar table any more, so the on-disk attribute type is
  unchanged and no longer coupled to `IoElement`. This also removed the
  `duplicate` communicator parameter from the three parallel attribute readers
  that only used it for that payload-table lookup.

## Tests that pin the invariants

- Doctests on `SupportedScalar`, `OrderedScalar` (`pencil-array`) and
  `IoElement` (`pencil-io`): each supported type satisfies the bound, and
  `compile_fail` examples reject `u8` and an ordered `Complex64`.
- `pencil-array` `tests/collectives.rs`: `run_integer_overflow_tests` (local
  `i32` partial overflow,
  `i32` and `i64` cross-rank checked folds), and the mapped `sum_by` overflow at
  `[i32::MAX, 1, -1]`.
- `pencil-array` `tests/mapped_reduction_alloc.rs`: the integer partials
  allocation-failure injection now runs on `i32`.
- `pencil-array` `tests/alltoallv_transpose.rs`: unchanged #224 `Vec<u8>`
  regression case.
- `pencil-io` `tests/catalog.rs`: the v4 header byte fixture pins codes and
  widths `5/4`, `7/8`, `9/4`, `10/8`, `11/8`, `12/16`, and the retired loop plus
  the mixed `[f64, retired u8, f64]` named container cover `read`, `catalog`, and
  session open with destinations asserted untouched; an uncommitted retired
  tail keeps the committed prefix readable.
- `pencil-io` `tests/mpi_io.rs`, `tests/chunked.rs`, `tests/serial_hdf5.rs`,
  `tests/hdf5_io.rs`: retired-code cases for the single-file v1 header, PNCHUNK4,
  serial HDF5, and parallel HDF5 read plus catalog.
- `pencil-io` `tests/serial_hdf5.rs` also keeps the `u64` attribute datatype
  assertion for the decoupled header attributes, and checks that a retired code
  in a v3 header is still reported as a metadata mismatch.

## Verification

Commands and results are recorded in the change description. Environment: Open
MPI 5, serial and parallel HDF5, `rustc` stable and MSRV `1.96.0`, toolchain
`x86_64-unknown-linux-gnu`. Mesh sizes: 1, 4, and 6 ranks for the
`pencil-array` suites, which assert their supported rank counts themselves; 1,
2, 4, and 6 ranks for the `pencil-io` suites.
