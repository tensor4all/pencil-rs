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

Install serial HDF5 1.12.1 or newer (discoverable via `pkg-config` or
`HDF5_DIR`). Serial file handles disable HDF5 file locking via a per-file FAPL,
though `HDF5_USE_FILE_LOCKING` can override it and same-file access still
requires external serialization. Cargo features are additive, so enabling `mpi`
or `parallel-hdf5` requires `system` to select the supported MPI backend.

`write_hdf5_serial` (`&[T]`, exclusive create without overwrite or rollback) and
`read_hdf5_serial` (`&mut [T]`, destination preserved on error) take `(path,
global_shape, extra_shape, buffer)` with `T: IoElement` in logical column-major
`[spatial..., extra...]` order (first axis fastest):

```rust
use pencil_io::{IoError, read_hdf5_serial, write_hdf5_serial};

fn main() -> Result<(), IoError> {
    let (global_shape, extra_shape) = ([2, 3], [2]);
    let values: Vec<f64> = (0..12).map(f64::from).collect();
    write_hdf5_serial("field.h5", &global_shape, &extra_shape, &values)?;
    let mut destination = vec![0.0; values.len()];
    read_hdf5_serial("field.h5", &global_shape, &extra_shape, &mut destination)?;
    assert_eq!(destination, values);
    Ok(())
}
```

Single-dataset HDF5 files store `/pencil_io_v4/data` with metadata attributes
and a commit marker (parallel named datasets use `/pencil_io_named_v4`, session
trees use `/pencil_io_tree_v4`, and collections append the member count as the
final extra axis). The HDF5 C-order dataspace and chunk options reverse logical
`[spatial..., extra...]` axes once at the native boundary while shape attributes
and catalogs stay logical. Supported scalars `i32`, `i64`, `f32`, `f64`, and
little-endian `{r,i}` `num_complex::Complex<f32>`/`Complex<f64>` use v4 codes
`5, 7, 9, 10, 11, 12` (retired codes `1, 2, 3, 4, 6, 8` return
`IoError::UnsupportedScalar`). Serial mode excludes named datasets,
collections, catalogs, sessions, and raw reads.

```bash
cargo test -p pencil-io --no-default-features --features hdf5 --locked
cargo clippy -p pencil-io --no-default-features --features hdf5 --all-targets --locked -- -D warnings
cargo doc -p pencil-io --no-default-features --features hdf5 --no-deps --locked
```

## Collective I/O (`mpi` / `parallel-hdf5`)

Participating ranks must issue collective open, read, write, and close calls in
the same order with matching global and extra shapes, scalar type, process
grid, ordered decomposition axes, memory permutation, and path (within the
64 KiB per-rank and 64 MiB total descriptor bounds). Coordinate local failures
before the next collective, drop MPI-owned values before `MPI_Finalize`, and
**call `session.close()` collectively before `MPI_Finalize`** (dropping an open
session is fail-stop).

MPI local payloads cap at `2147483647` bytes per rank (`local_elements *
scalar_width`, up to `268435455` `f64` elements). Exceeding the cap returns
`IoError::SizeLimit { what: "MPI local byte count" }` (wrapped per API) on all
ranks before packing or staging. Collections check combined local payloads and
sessions check each record (not whole files or containers), while successful
calls still pack and stage full local payloads and HDF5 or metadata-only
catalogs have no MPI local byte cap. Named containers and sessions use v4
`PIONAM04`/`PIOREC04` framing in logical `[spatial..., extra...]` order,
whereas rank-contiguous `PNCHUNK4` files store physical rank slices.

Open MPI 4.1.6 can lose collective writes. Update to 4.1.7+ or 5.0.6+, or run
local-filesystem jobs with `mpiexec --mca fs_ufs_lock_algorithm 3` (prefer
updating on NFS). See
[the known-issue notes](https://github.com/tensor4all/pencil-rs#open-mpi-416-collective-write-data-loss).

## Compatibility notes

The #161..#204 refactors keep public signatures while changing four outcomes:

- Named v1 file-size mismatches across ranks return
  `NamedIoError::Io(IoError::InvalidFile { reason: "file size differs between ranks" })`
  instead of `CollectiveDescriptorMismatch`, matching `read_mpi` (#187).
- `MPI_File_set_view` failures in named, raw, and session reads preserve
  `IoError::Mpi { operation: "MPI_File_set_view", code }` while payload-read
  failures stay `CollectivePrecondition` (#164).
- Mixed HDF5 metadata verdicts return `MetadataMismatch` on all ranks rather
  than `CollectivePrecondition` on passing ranks, while unanimous failures keep
  each rank's local error (#180).
- `element_count` checks zeros first, accepting zero-extent arrays after
  overflowing prefixes while rejecting nonzero overflows with `SizeLimit` (#193).

No Julia, FFTW, or GPU is required. If transforms are also needed, use
`tenferro-fft` directly for local real-to-real transforms and `pencil-fft` for
the distributed and native FFTW paths. Source license: MIT OR Apache-2.0; see
LICENSE-MIT, LICENSE-APACHE, and NOTICE.md for attribution and the distinct
optional FFTW licensing obligations.
