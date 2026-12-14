# pencil-io

Collective MPI-IO for `pencil-array` views, plus optional serial or parallel
HDF5 storage. This is an I/O layer, independent of FFT providers.

Requires Rust 1.96 or newer. Native dependencies depend on the selected features:

- `system` (default): selects rsmpi-rt 0.9.0's system backend and enables the
  MPI APIs (`mpi`), including MPI-IO, named datasets, collections, and persistent
  sessions. Requires native MPI headers, `mpicc`, and libclang; build and run
  with the same MPI implementation. HDF5 is not needed.
- `mpi`: enables the MPI APIs and `pencil-array` dependency, but does not select
  an MPI backend on its own; use `system` for the supported backend.
- `hdf5`: serial HDF5 over flat slices. Requires native serial HDF5 1.12.1 or
  newer. Disable default features to exclude MPI and `pencil-array`; use a serial
  HDF5 build to avoid native MPI dependencies as well.
- `parallel-hdf5`: enables `mpi`, `hdf5`, and HDF5 MPIO support; use with
  `system`. Requires native parallel HDF5 1.12.1 or newer, built against the same
  MPI implementation; a serial HDF5 installation is insufficient for this feature.

## Serial HDF5 without MPI

```toml
[dependencies]
pencil-io = { version = "0.1.0", default-features = false, features = ["hdf5"] }
```

Install serial HDF5 1.12.1 or newer (for example, the Debian/Ubuntu
`libhdf5-dev` package if it provides that version). Discovery uses `pkg-config`
or `HDF5_DIR`. Serial file handles disable HDF5 file locking through a per-file
FAPL, but same-file access still requires external serialization.
`HDF5_USE_FILE_LOCKING` can override that FAPL setting; this library does not
modify the environment variable. Cargo features are additive: enabling `mpi` or
`parallel-hdf5` brings in MPI APIs, but `system` is required to select the
supported backend.

Both serial functions take `(path, global_shape: &[usize], extra_shape: &[usize],
buffer)` and return `Result<(), IoError>`; the buffer is `&[T]` for writing and
`&mut [T]` for reading, with `T: IoElement`. Supply the complete buffer in
logical column-major `[spatial..., extra...]` order with the first axis fastest.
For example, two `[2, 3]` arrays:

```rust
use pencil_io::{IoError, read_hdf5_serial, write_hdf5_serial};

fn main() -> Result<(), IoError> {
    let global_shape = [2, 3];
    let extra_shape = [2];
    let values: Vec<f64> = (0..12).map(f64::from).collect();
    // field.h5 must not already exist: writes never overwrite a file.
    write_hdf5_serial("field.h5", &global_shape, &extra_shape, &values)?;
    let mut destination = vec![0.0; values.len()];
    read_hdf5_serial("field.h5", &global_shape, &extra_shape, &mut destination)?;
    assert_eq!(destination, values);
    Ok(())
}
```

The single versioned dataset `/pencil_io_v4/data` uses the same format as the
parallel HDF5 APIs, including metadata and the commit marker. On disk, the
native HDF5 C-order dataspace reverses the logical `[spatial..., extra...]`
axes once, so the payload stays logical column-major with the first axis
fastest while the shape attributes stay logical; chunk extents requested through
the parallel writer options are logical and are reversed once at the native
boundary. Parallel named datasets live under `/pencil_io_named_v4`, the session
tree uses `/pencil_io_tree_v4`, and a collection's member count is its final
combined extra axis. Catalogs report logical global and extra shapes. Six
scalar representations are supported: `i32`, `i64`, `f32`, `f64`, and
`num_complex::Complex<f32>`/`Complex<f64>`. Their v4 on-disk type codes are
fixed at 5, 7, 9, 10, 11, and 12; a file that stores one of the retired codes
1, 2, 3, 4, 6, or 8 is reported as `IoError::UnsupportedScalar`. Complex values use
little-endian `{r,i}` compound types. A returned read error preserves the entire
destination. Writes exclusively create files; failed writes may leave a file
behind, with no rollback or crash-recovery promise. The serial API is limited
to this single-dataset format, not named datasets, collections, catalogs,
sessions, or raw input.

```bash
cargo test -p pencil-io --no-default-features --features hdf5 --locked
cargo clippy -p pencil-io --no-default-features --features hdf5 --all-targets --locked -- -D warnings
cargo doc -p pencil-io --no-default-features --features hdf5 --no-deps --locked
```

## Collective I/O (`mpi` / `parallel-hdf5`)

Every participating rank must enter collective open/read/write/close operations
in the same order with descriptors that agree on the global and extra shapes,
element type, process grid, ordered decomposition axes, memory permutation, and
path. Rank-to-rank agreement allows one 64 KiB descriptor per rank and 64 MiB
in total across all ranks, including 8 bytes per decomposition axis. Coordinate
local failures before
the next collective. **Call persistent `session.close()` collectively before
MPI finalization.** Dropping an open session is fail-stop, not an implicit
rank-local close. Drop other MPI-owned objects before finalization as well.

MPI local payloads are limited to 2147483647 bytes/rank, checked as
`local_elements * scalar_width` (for `f64`, up to 268435455 elements). Every
rank returns the same underlying `IoError::SizeLimit` with
`what == "MPI local byte count"` (wrapped by the API's error type) before
packing or staging when any rank exceeds it. Collections apply the limit
to their combined payload and sessions to each record; this is not a whole-file
or container cap. Existing dimension, start and offset representation limits
remain. Normal successful paths still pack the full local payload and allocate
byte or typed staging. HDF5 and metadata-only catalogs are not subject to this
MPI limit. See the API documentation for each wrapper error type.
Consult the API documentation for file formats and per-operation guarantees.
The named container and persistent-session APIs use the v4 `PIONAM04` /
`PIOREC04` framing, and rank-contiguous files use the v4 `PNCHUNK4` framing.
Named payloads follow the logical `[spatial..., extra...]` column-major order;
rank-contiguous files store each rank's physical slice order.

Open MPI 4.1.6 can lose collective-write payloads; update to 4.1.7 or later
(5.0.6 or later also works) or launch with
`mpiexec --mca fs_ufs_lock_algorithm 3`. That lock algorithm setting targets
local filesystems; on NFS, prefer updating. See
[the known-issue notes](https://github.com/tensor4all/pencil-rs#open-mpi-416-collective-write-data-loss).

## Compatibility notes

The #161-#204 refactors keep the public function signatures and types, but
change these error and acceptance outcomes:

- A named v1 file whose size differs between ranks returns
  `NamedIoError::Io(IoError::InvalidFile { reason: "file size differs between ranks" })`
  instead of `CollectiveDescriptorMismatch`, matching `read_mpi` (#187).
- A native `MPI_File_set_view` failure in named, raw, and session reads preserves
  `IoError::Mpi { operation: "MPI_File_set_view", code }` instead of collapsing
  to `CollectivePrecondition`; payload-read failures remain
  `CollectivePrecondition` (#164).
- A mixed HDF5 metadata decision returns `MetadataMismatch` on every rank rather
  than `CollectivePrecondition` on the ranks whose local check passed. When
  every rank fails its own metadata check, each rank keeps its local error
  (for example `IncompleteFile`) (#180).
- `element_count` is zero-first: an empty array with a zero extent is accepted
  even when earlier extents would overflow; a nonzero shape that overflows is
  still rejected with `SizeLimit` (#193).

There is no `CHANGELOG` in this repository; the audit worklog is the migration
record.

No Julia, FFTW, or GPU is required. If transforms are also needed, use
`tenferro-fft` directly for local real-to-real transforms and `pencil-fft` for
the distributed and native FFTW paths. Source license: MIT OR Apache-2.0; see
LICENSE-MIT, LICENSE-APACHE, and NOTICE.md for attribution and the distinct
optional FFTW licensing obligations.
