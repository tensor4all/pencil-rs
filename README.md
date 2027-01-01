# Pencil Arrays for Rust

A column-major, MPI-distributed multidimensional array foundation inspired by
PencilArrays.jl, with a separately layered FFT implementation.

The workspace contains the `pencil-array` core crate, the FFT `pencil-fft`
crate, and the separate `pencil-io` crate. `pencil-array` is intentionally
independent of FFTW and any FFT-specific API. Every transform this project runs
comes from `tenferro-fft`: local DCT/DST-I-IV and DHT on its CPU or `fftw`
backend used directly, and distributed R2R/DHT and Fourier families through the
unified `MpiFftPlan`. `pencil-fft` keeps the `f32`/`f64` scalar types and the
optional MPI layer; it holds no local transform kernel and no native FFTW
binding of its own.
`r2rn` and `dhtn` provide the eight R2R kinds per logical axis for real and
complex `f32`/`f64` over the existing checked transports.

`Pencil` describes spatial distribution. `PencilArray` owns one layout and
one local buffer. `ManyPencilArray` owns a buffer large enough for several
registered layouts and exposes only its active layout. `get_global` is a
noncollective, local-only lookup: remotely owned or out-of-range coordinates
return `None`. `Pencil::local_grid` borrows one complete global coordinate
slice per spatial axis and iterates this rank's spatial coordinates in physical
memory order; each extra batch repeats that spatial grid.

**Column-major layout contract.** Logical shapes are `[spatial..., extra...]`;
the physical buffer is compact `[permuted spatial..., extra...]` column-major
with the first physical axis fastest. Extra axes remain outside spatial
permutation and MPI partitioning. The array crate's default decomposition is
the trailing `M` spatial axes; Cartesian grid, rank/coordinate enumeration, and
floor partition rules are unchanged. The distributed transforms use the
same column-major layout as `pencil-array`. In `pencil-io`, v4 single-dataset
and named payloads use the same logical layout. The rank-contiguous v4 format
instead stores each rank's physical-order block. There is no row-major
compatibility mode or persisted-data backward-compatibility promise.

`LocalTransposePlan` provides process-local memory-axis permutations. `AllToAllvTransposePlan` and
`PointToPointTransposePlan` provide checked distributed redistribution through
out-of-place views and shared-storage in-place execution. `SpatialRemapPlan`
provides reusable affine per-axis sign/offset remapping across arbitrary pencil
decompositions, with collective descriptor checks and allocation-free apply.

<a id="distributed-r2r-dctdst"></a>
## Unified distributed FFT plan

Enable `pencil-fft/system` for `MpiFftPlan<Tin, Tout, N, M>` (`fftn`, `rfftn`,
`irfftn`, `r2rn`, `dhtn`). Every transform kernel comes from `tenferro-fft`.
The caller owns the `CpuEngine`. Pass `Ok(&mut engine)` last at construction
and `&mut engine` last on every execution. Use `CpuEngine::serial()` or reserve
a team per rank with `CpuEngine::try_new(pool)`. CPU widths may differ by rank.
For hybrid runs request at least `MPI_THREAD_FUNNELED` and keep MPI calls and
MPI object destruction on the initializing thread. Non-overlapped FFTs reuse
the same team for large local transposes and distributed unpacking. Applications
can also pass `engine.exec()?.into_token()` directly to the
[`pencil-array` transpose methods](crates/pencil-array/README.md#caller-owned-transpose-workers).
Packing and overlapped exchanges keep their serial copy paths.
Axis resolution, real-axis-last and `irfftn` `shape` rules, `FftNorm` and
`R2rNorm` scaling, local-matching DC/Nyquist imaginary handling, in-place
`MpiFftInPlaceArray` carriers, `MpiFftRunOptions` (`timing` and `overlap`), and
FFTW provider agreement are documented in the
[`pencil-fft` README](crates/pencil-fft/README.md#distributed-transforms) and
[MPI example](crates/pencil-fft/examples/mpi_directions.rs).

Each local stage folds buffers into column-major `[leading, line, trailing]`
views. Construction warms both directions on the supplied engine. Reuse it and
retain its scratch for allocation-free local stages from the first execution.
The caller controls `CpuEngine::set_buffer_pool_limit_bytes`. The default
100 MiB normally covers 1D lane scratch. A different compatible engine or an
evicted buffer may require another warm-up. The distributed backend pins
three crates.io releases: `tenferro-fft` 0.18.0, `tenferro-cpu` 0.17.0, and
`tenferro-tensor` 0.17.0. The collective descriptor includes all three versions
so ranks with different backends reject the plan before execution.
The `local-fft` CI job verifies that `--no-default-features` and the weak
`--features fftw` pull in neither `tenferro-*` nor MPI, while
`--features system,fftw` enables `tenferro-fft/fftw`.

Alltoallv and point-to-point construction and execution are collective: every
rank must use the same source communicator context, API, order, `T`, and
correct `Equivalence`. Source and destination pencils must share the same
`MpiTopology` object and global shape and differ in exactly one ordered
decomposition position. Descriptor checks catch common mismatches but do not
replace that communicator, collective-order, type, or `Equivalence` contract.

`TransposeError`, `TransposeWorkspace<T>`, and
`TransposeWorkspaceRequirements` are the canonical shared API. The older
`AllToAllvTransposeError`, `AllToAllvTransposeWorkspace<T>`, and
`AllToAllvTransposeWorkspaceRequirements` names are compatibility aliases for
the same types. `workspace_requirements` and
`TransposeWorkspace::from_vecs` are noncollective and do not call MPI;
execution checks initialized `len` (not capacity) and does not resize or
reallocate workspace vectors. Alltoallv execution makes no Rust heap
allocation of its own, and point-to-point execution allocates only its receive
and send request vectors; caller `Equivalence` implementations and overlap
callbacks may still allocate. An Alltoallv transpose nested inside a caller's
`Equivalence` on the same plan works, but allocates its per-peer counts on
every call. Each peer count must fit `mpi::Count`; Alltoallv
additionally requires each displacement to fit `mpi::Count`. Segment ends,
total lengths, and point-to-point displacements use checked `usize` arithmetic
and may exceed `mpi::Count::MAX`. All segments and view/workspace lengths are
validated before payload communication. Ordinary out-of-place preflight
errors preserve the source, destination, and workspace. Ordinary in-place
errors preserve the array state, active data, and workspace for both
Alltoallv and point-to-point. Point-to-point uses a fixed internal tag on the
topology-owned changed-axis context, posts all receives before sends, waits for
every request, and must not overlap unfinished transposes on that context. MPI
failures, arbitrary panics, and process loss do not guarantee global recovery;
an unfinished request scope may abort.

## Borrowing external CPU buffers

`PencilArrayView::from_slice(&pencil, &extra_shape, &buffer)` and
`PencilArrayViewMut::from_slice_mut(&pencil, &extra_shape, &mut buffer)` attach
checked pencil metadata to caller-owned storage without allocation, copying or
ownership transfer. The slice must contain exactly the full local buffer in
compact column-major `[permuted spatial..., extra...]` order, with the first axis
varying fastest. Metadata and storage remain borrowed for the view's lifetime;
mutable views retain Rust's exclusive
borrow rules. Zero-length layouts are valid, and elements need not implement
`Clone`. Existing view-based pointwise, reduction, transpose and I/O operations
accept these views. This does not introduce arbitrary-stride views or an
`ndarray`/GPU storage framework.

## Global array collectives

`pencil-array` provides collective `global_sum`, `global_min`, `global_max`,
`l2_norm`, `any`, `all`, `sum_by`, and `norm_by` operations, plus root
`gather`. Numeric reductions use the sealed `i32`, `i64`, `f32`, `f64`, and
complex scalar set, so only the four ordered reals have `global_min` and
`global_max`; integer sums are checked and floating-point NaN and
infinity results follow the documented IEEE policy. Methods are available on
`PencilArray` and `PencilArrayView`; free
functions take a validated view. `ManyPencilArray` intentionally has no direct
collective methods: coordinate `active_view()` validity across ranks first,
then call the corresponding view method or free function. Gather returns
logical `[spatial..., extra...]` column-major order on the root and `None`
elsewhere; all ranks validate descriptors, counts, and root allocation before
payload communication.

## Checked pointwise operations and multi-input reductions

`pointwise2` and `pointwise2_views` write a caller-provided output; the
`pointwise2_in_place` and `pointwise2_in_place_views` forms update the left input
without cloning it. Inputs must have the same spatial pencil layout and extra
rank. An input extra extent may be one or the output extent, so extra axes can
broadcast without expanding a temporary. Scalars can be captured by the closure.
Traversal follows physical spatial storage order. These operations are local,
not MPI collectives: they never redistribute a spatial singleton. Validation
errors preserve the output and invoke no callback; a callback panic can leave
partial output.

`map_reduce2` adds two-input mapped reduction with an explicit neutral value and
an associative reducer. It folds each rank locally, gathers one scalar partial
per rank, then folds in rank order: the deliberate O(P) storage/communication
cost avoids Rust callbacks inside MPI. Callback semantics, associativity and
neutrality are caller obligations; callbacks must not panic or call MPI.
`zip_sum_by` and `zip_norm_by` retain the existing checked-integer/IEEE and scaled
norm policies. `min_by` and `max_by` reduce mapped values and return `None` for
a globally empty input. New collective descriptors agree both layouts and exact
neutral bits before invoking callbacks or exchanging typed data.

### Three or more inputs

`pointwise3` accepts three differently typed inputs; `pointwise_many` accepts an
arbitrary nonempty slice of same-typed inputs. Both have borrowed-view and
in-place counterparts, using checked singleton-extra broadcasting and reusable
O(input count × extra rank) mapping/reference storage, not per-point allocations
or full input clones. `MultiInputError` identifies invalid inputs without changing
the original `PointwiseError` variants.

`map_reduce3` and `map_reduce_many` add custom multi-input folds. The many-input
collective accepts a Cartesian communicator explicitly so even an empty or
rank-dependent input list can be rejected through the common header. Every input,
output scalar, neutral value and broadcast shape is checked before callbacks.
`sum_many_by`, `norm_many_by`, `min_many_by`, and `max_many_by` retain the checked
integer, scaled norm and IEEE policies. Reducers must be deterministic,
associative and neutral-compatible; their results must not depend on mutable
invocation count/order. Callbacks must not panic or call MPI. Empty many-input
lists are rejected; zero-element arrays remain valid.

## Collections of separate arrays

`MpiFftPlan` provides `forward_many_into`, `inverse_many_into`, and same-type
`forward_many_in_place` and `inverse_many_in_place` over standard slices with
one shared workspace (see [`pencil-fft`](crates/pencil-fft/README.md#distributed-transforms)
for collection agreement, preflight, indexed `CollectionError`, and fail-stop
panic rules).

`pencil-io` (`system`, plus `parallel-hdf5` for HDF5 counterparts) provides
`write_mpi_collection`, `read_mpi_collection`, `write_mpi_named_collection`,
`append_mpi_named_collection`, `read_mpi_named_collection`, and their HDF5
forms over explicit Cartesian communicators and view slices, storing one
`[spatial..., extra..., member]` payload after agreeing names, options, and all
members. MPI collection payloads check their combined local bytes against the
[per-rank MPI local payload limit](#native-collective-io) before staging or
combined typed allocation (HDF5 collections have no MPI byte cap). Collection
reads stage one combined byte payload and decode directly into member views
only after native cleanup and collective agreement.

## Optional native CPU FFTW backend

Enable `pencil-fft` with `system,fftw` (`fftw` alone is weak) to run any
distributed family on `tenferro-fft`'s native FFTW backend. Install the provider
from `Fftw::load(planning, threads)` on the caller's engine. Use one FFTW thread
with a multi-threaded CPU team, or a serial engine for threaded FFTW (see
[`pencil-fft`](crates/pencil-fft/README.md#distributed-transforms) for
`FftwPlanning` modes, `f32`+`f64` and >= 3.3.9 thread runtime requirements, and
[#verification](#verification) for the opt-in `fftw_local` and
`distributed_unified_fftw` commands).

**Licensing.** Workspace source is licensed under MIT OR Apache-2.0
(`LICENSE-MIT`, `LICENSE-APACHE`). FFTW is GPL-2.0-or-later or commercially
licensed, no FFTW source or binary is vendored, and dynamic loading is **not**
a GPL exemption (see [`NOTICE.md`](NOTICE.md)).

## Serial HDF5 without MPI

`pencil-io` supports MPI-free flat-slice I/O via `default-features = false,
features = ["hdf5"]` against serial HDF5 >= 1.12.1 (`pkg-config` or `HDF5_DIR`).
`write_hdf5_serial` and `read_hdf5_serial` read and write `/pencil_io_v4/data`
in logical `[spatial..., extra...]` column-major order with exclusive file
creation, preserved read destinations on error, and per-file FAPL lock
disabling (see the [working slice example and feature rules](crates/pencil-io/README.md#serial-hdf5-without-mpi)).

The focused serial CI checks select only `pencil-io`:

```bash
cargo test -p pencil-io --no-default-features --features hdf5 --profile ci --locked
cargo clippy -p pencil-io --no-default-features --features hdf5 --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p pencil-io --no-default-features --features hdf5 --no-deps --locked
cargo tree -p pencil-io --no-default-features --features hdf5 --edges normal,build --prefix none --locked
# Normal/build tree must contain no mpi, rsmpi-rt, mpi-sys, rsmpi-sys, pencil-array, or build-probe-mpi.
```

## Native collective I/O

With default `system`, `pencil-io` persists `PencilArray` views collectively in
decomposition-independent v4 little-endian `[spatial..., extra...]` order via
MPI byte-subarray views (exclusive create, flushed commit markers, writer
layout stored as provenance with grid rank <= spatial rank, staged reads
committed only after validation and cleanup, and fail-stop MPI abort on
unrecoverable native handle cleanup failures). Open MPI 4.1.6 can lose
collective writes; update or apply [the workaround](#open-mpi-416-collective-write-data-loss).

**Per-rank MPI local payload limit.** Every MPI-IO path caps each local payload
at `2147483647` bytes per rank (`local_elements * scalar_width`, up to
`268435455` `f64` elements). If any rank exceeds that cap, all ranks return
`IoError::SizeLimit { what: "MPI local byte count" }` (wrapped by the path's
error type) before packing or staging, preserving read destinations and leaving
sessions usable. Collections apply this cap to combined local payloads, while
named containers and sessions apply it per record (not to the whole file or
container). Normal calls still pack and stage full local payloads, native
dimension and offset limits remain, and HDF5 or metadata-only catalog calls are
exempt.

With `system,parallel-hdf5` (native parallel HDF5 >= 1.12.1 via `pkg-config` or
`HDF5_DIR`), `write_hdf5` and `read_hdf5` store `/pencil_io_v4/data` using
collective `H5FD_MPIO_COLLECTIVE` transfers (not Julia PencilIO wire format; no
overlapping calls on the view's communicator). Shared `mpi-sys` lockfile
entries and `ldd` provenance checks do not prove native MPI/HDF5 ABI
compatibility on their own, so verify matching headers and exercise runtime
parallel I/O together.

### Named datasets and append

`write_mpi_named`, `append_mpi_named`, and `read_mpi_named` manage append-only
`PIONAM04`/`PIOREC04` v4 containers, and `write_hdf5_named`,
`append_hdf5_named`, and `read_hdf5_named` (`parallel-hdf5`) use
`/pencil_io_named_v4` with injectively encoded UTF-8 keys and per-dataset
commit markers. Duplicate keys fail before mutation, v1..v3 headers are
rejected, `NamedIoError` preserves underlying `IoError` and commit-uncertainty
variants, and neither backend promises crash-atomic journaling or process-loss
recovery. Named MPI reads still recover earlier committed records before a
damaged tail, whereas append, strict catalogs, and session `open_append` reject
that tail with `InvalidTail`. Each MPI record checks the
[per-rank MPI local payload limit](#native-collective-io).

### Explicit raw input and I/O controls

`read_mpi_raw(path, view_mut, RawReadOptions)` reads headerless logical
`[spatial..., extra...]` payloads at an explicit byte offset and
native/little/big byte order (prefixes and trailing bytes allowed within file
and count bounds, [per-rank MPI local payload limit](#native-collective-io)
enforced before staging, destination preserved on error, and never used as an
implicit fallback by versioned readers).

`*_with_options` variants accept `MpiIoOptions`, `Hdf5ReadOptions`, or
`Hdf5WriteOptions` for `MpiIoMode`, validated MPI hints, logical HDF5 chunk
extents (reversed once at the C-order boundary without dataset resizing), and
HDF5 `shuffle(true)` / `deflate(0..=9)` filters (requiring explicit chunks,
collective writes including empty local ranks, and pre-open filter capability
checks without silent fallback). `MpiIoMode::Independent` affects payload
transfers only: all ranks still run metadata, validation, commit, and cleanup
in order, and same-file writers across jobs or communicators require external
serialization.

### Dataset catalogs

`read_mpi_catalog`, `read_mpi_named_catalog`, and `read_hdf5_catalog` take an
explicit Cartesian communicator and return strict metadata-only `DatasetInfo`
snapshots (optional UTF-8 names, `ScalarType`, verbatim spatial and extra
shapes, and writer provenance; Unix path bytes supported). Malformed or
incomplete records, bad tails, or non-hard-link HDF5 objects reject the whole
catalog after cleanup without reading payloads or inferring raw formats.

### Rank-contiguous MPI files

`write_mpi_chunked` and `read_mpi_chunked` use the v4 `PNCHUNK4` rank-block
format (1 MiB metadata cap, exclusive create,
[per-rank MPI local payload limit](#native-collective-io), and `MpiIoOptions`
transfer controls), while `read_mpi_chunked_catalog` inspects metadata only
without a local payload cap. Each rank writes one physical-order little-endian
block in rank order, and reads require the writer's exact process grid,
ownership, decomposition, permutation, and file length before updating the
destination after cleanup agreement.

### Persistent parallel file sessions

`MpiFileSession` (`create`, `open_read`, `open_append`, `write_named`,
`read_named`, `catalog`, `flush`, `close`) retains a native MPI file and
duplicated communicator over `PIONAM04`/`PIOREC04` containers (fixing MPI hints
and mode at open and enforcing the [per-rank MPI local payload limit](#native-collective-io)
per record). With `parallel-hdf5`, `Hdf5FileSession` retains an HDF5 file for
real groups and datasets under `/pencil_io_tree_v4` (`create_group` for one
child under an existing parent, `write` rejecting overwrite or resize, `read`,
`catalog`; tree inspection in `open_append` and `catalog` rejects soft/external
links, hard-link aliases or cycles, and paths exceeding depth 32, 65,536
objects, 255-byte components, 4,096-byte paths, or 16 MiB of aggregate path and
dataset metadata).

**Call `session.close()` collectively before `MPI_Finalize`.** Close takes
`&mut self` so preflight mismatches remain retryable, whereas dropping an open
session is fail-stop. Every call agrees on the borrowed communicator and a
unique per-open ID (do not overlap calls on that communicator; external writer
serialization still applies). Ordinary preflight errors keep the session
usable, uncertain mutations poison it until close, and session reads commit
after per-operation cleanup agreement.

Run the MPI-IO integration test at the required 1/2/4/6 rank matrix. Each
launch runs one exact test function and stops the loop on a nonzero status:

```bash
for n in 1 2 4 6; do
  timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-io --test mpi_io --locked \
      mpi_io_preserves_logical_order_and_rejects_bad_files \
      -- --exact --nocapture --test-threads=1 || exit $?
done
```

The integration cases cover every supported scalar family (`i32`, `i64`,
`f32`, `f64`, and complex `f32`/`f64`),
changed decompositions and permutations, committed-marker rejection, and
empty local ranks.

With parallel HDF5 configured, run the corresponding 1/2/4/6 HDF5 matrix. Each
launch runs one exact test function and stops the loop on a nonzero status:

```bash
for n in 1 2 4 6; do
  timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-io --features system,parallel-hdf5 --test hdf5_io --profile ci --locked \
      parallel_hdf5_preserves_logical_order_and_rejects_bad_files \
      -- --exact --nocapture --test-threads=1 || exit $?
done
```

The feature-enabled build checks used by CI are:

```bash
pkg-config --exists hdf5-openmpi
pkg-config --exists hdf5
cargo check -p pencil-io --features system,hdf5,parallel-hdf5 --all-targets --locked
cargo test -p pencil-io --no-default-features --features system --test mpi_io --no-run --profile ci --locked
cargo test -p pencil-io --features system,parallel-hdf5 --test hdf5_io --no-run --profile ci --locked
cargo clippy -p pencil-io --features system,hdf5,parallel-hdf5 --all-targets --locked -- -D warnings
cargo doc -p pencil-io --features system,hdf5,parallel-hdf5 --no-deps --locked
timeout --kill-after=5s 120s mpiexec --oversubscribe -n 1 \
  cargo test -p pencil-io --features system,parallel-hdf5 --lib \
  tests::post_cleanup_errors_preserve_destination_and_valid_commits --profile ci --locked \
  -- --exact --nocapture --test-threads=1 || exit $?
```

For the declared MSRV, run
`cargo +1.96.0 check --workspace --all-targets --locked` and
`cargo +1.96.0 check -p pencil-io --features system,hdf5,parallel-hdf5 --all-targets --locked` before the native
matrix.

After building the HDF5 test binary, resolve its exact executable path via
Cargo's JSON artifact output (avoiding `.d` dep-info files and stale hashes) and
record its native libraries before running the matrix. These commands collect
provenance, not a standalone ABI proof:

```bash
hdf5_bin=$(cargo test -p pencil-io --features system,parallel-hdf5 --test hdf5_io --no-run --profile ci --locked --message-format=json |
  python3 -c 'import json,sys; p=[r["executable"] for line in sys.stdin for r in [json.loads(line)] if r.get("reason")=="compiler-artifact" and r.get("executable") and r["target"]["name"]=="hdf5_io" and r["profile"]["test"]]; assert len(p)==1,p; print(p[0])')
ldd "$hdf5_bin" | grep -E 'lib(hdf5|mpi|open-rte|open-pal)'
mpiexec --version
pkg-config --modversion hdf5-openmpi
```

## Prerequisites

- Rust stable (MSRV `1.96.0`; Rust 1.85..1.95 are unsupported).
- C MPI implementation (Open MPI or MPICH) with `mpicc` and `mpiexec` on
  `PATH`, plus libclang and C headers for bindgen (not needed for default
  MPI-free `pencil-fft` or serial-only `pencil-io`).
- Native serial or parallel HDF5 >= 1.12.1 for `pencil-io` `hdf5` /
  `parallel-hdf5`, and `f32`+`f64` FFTW runtimes (>= 3.3.9 with threads for
  multi-thread plans) for `pencil-fft` `system,fftw`.

### Open MPI 4.1.6 collective-write data loss

CI defines six jobs across two stacks:

- Five jobs run on Ubuntu 26.04: `local-fft`, `rust`, `msrv`, `serial-hdf5`,
  and `downstream-communicator`. `local-fft` and `serial-hdf5` have no MPI.
  `serial-hdf5` uses serial HDF5 only. The workflow
  records MPI version output; Open MPI 5.0.10 was previously confirmed as
  historical context, not inferred from the Ubuntu release.
- `mpi-io-openmpi4` runs on Ubuntu 24.04 and requires Open MPI 4.1.x. The
  current package is 4.1.6. It covers MPI-IO only, with the workaround below;
  its matrix is 1/4/6 ranks, while the normal `rust` job covers 1/2/4/6 for
  MPI-IO and HDF5.

On Open MPI 4.1.6 the default MPI-IO component (OMPIO) can lose collective
writes: the write returns `Ok` and the commit marker is present, but parts of
the payload stay zero. It reproduced at four ranks with a `[4, 1]`
decomposition under default settings.

Confirmed affected: ordinary MPI-IO writes, named datasets and append, and
`MpiFileSession`. Other collective-write paths (collections, chunked I/O,
external views) can be affected as well. Parallel HDF5 on top of OMPIO is
untested.

The cause is an upstream bug,
https://github.com/open-mpi/ompi/issues/12718. It was reproduced with Ubuntu's
`4.1.6-7ubuntu2`; earlier versions were not checked exhaustively. The source
fix is in 4.1.7 and later (commit 6973c470) and in 5.0.6 and later (commit
0f1fea8f); 5.0.10 was verified.

Workarounds, in order:

1. Update to Open MPI 4.1.7 or later, or to 5.0.6 or later.
2. On a local filesystem, keep 4.1.6 and set the lock algorithm for every rank
   from launch:

   ```bash
   mpiexec --mca fs_ufs_lock_algorithm 3 ...
   ```

   ```bash
   export OMPI_MCA_fs_ufs_lock_algorithm=3
   ```

3. Alternatively, disable write data sieving or switch the IO component:
   `OMPI_MCA_fbtl_posix_write_datasieving=0` may slow down non-contiguous I/O,
   and `OMPI_MCA_io=romio321` needs `ompi_info | grep 'MCA io'` to confirm the
   component is available.

On NFS, 4.1.6 locks whole files by default and `3` switches that to range
locks, so prefer updating there. No workaround repairs files that are already
missing data; rewrite files written in an affected environment. pencil-io does
not change these settings itself.

### Choosing the MPI backend

MPI crates use [`rsmpi-rt`](https://crates.io/crates/rsmpi-rt) 0.9.0 under the
library name `mpi` (matching `tenferro-mpi` so shared applications use one
`Communicator` type and MPI initialization; Cargo does not unify `0.8.x` with
`0.9.x`). `rsmpi-rt` requires one explicit backend selected via the `system`
feature (`mpi-sys-backend`, enabled by default in `pencil-array` and
`pencil-io`, and implying `distributed` in `pencil-fft`; default `pencil-fft`
and serial-only `pencil-io` stay MPI-free):

```toml
pencil-array = { version = "0.1.0", default-features = false, features = ["system"] }
pencil-fft = { version = "0.1.0", features = ["system"] }   # implies `distributed`
mpi = { package = "rsmpi-rt", version = "0.9.0", default-features = false }
```

No `runtime` feature (`mpi-native-sys-backend`) is offered because `rsmpi-rt`
0.9.0 stubs `MPI_Allreduce`, `MPI_Alltoallv`, `MPI_Cart_create`,
`MPI_Dims_create`, and the reduction operations `pencil-array` calls (the
retired `mpi-rt-sys-backend`, `MPI_RT_LIB`, and `tools/rsmpi-rt.toml` patch are
gone). `tools/downstream-check` verifies single-`rsmpi-rt` unification:

```bash
cd tools/downstream-check
cargo tree -i rsmpi-rt --features system   # exactly one rsmpi-rt v0.9.0
mpiexec -n 2 cargo test --features system
```

## Verification

The following local checks use the default `system` MPI backend and Cargo's local `[profile.dev]` and `[profile.test]` profiles (`debug = 0`, `incremental = true`). Hosted CI passes `--profile ci` (`incremental = false`, `strip = "symbols"`) to workspace `cargo test` and `cargo build` invocations, while `downstream-communicator` stays on Cargo's default profile as an external-consumer check.

```bash
set -euo pipefail
cargo fmt --all -- --check
cargo test -p pencil-fft --no-default-features --locked
# Match package names and the comma-separated `{f}` tokens, not substrings.
# `fftw` is weak: without `system` it adds no tenferro backend and no MPI.
forbidden_local='(^|[[:space:]])(mpi|rsmpi-rt|pencil-array|tenferro(-[a-z0-9_-]+)?)([[:space:]]|$)'
cargo tree -p pencil-fft --no-default-features --edges normal --locked > /tmp/pencil-fft-local-tree.txt
if grep -Eq "$forbidden_local" /tmp/pencil-fft-local-tree.txt; then exit 1; fi
cargo tree -p pencil-fft --features fftw --edges normal --locked > /tmp/pencil-fft-native-tree.txt
if grep -Eq "$forbidden_local" /tmp/pencil-fft-native-tree.txt; then exit 1; fi
cargo tree -p pencil-fft --features system,fftw -e features --locked --prefix none --format '{p} [{f}]' \
  > /tmp/pencil-fft-distributed-tree.txt
if ! grep -Eq '^tenferro-fft .*\[([^][,]+,)*[[:blank:]]*fftw[[:blank:]]*(,[^][,]+)*\]([[:blank:]]+\(\*\))?$' /tmp/pencil-fft-distributed-tree.txt; then exit 1; fi
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy -p pencil-fft --features system --all-targets --locked -- -D warnings
cargo test --workspace --lib --locked
cargo check -p pencil-fft --features system --all-targets --locked
cargo test -p pencil-fft --features system --lib --locked
for n in 1 4 6; do
  timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-fft --features system --lib --locked \
      distributed::tests::in_place_transaction_poison_survives_error_and_panic \
      -- --exact --nocapture --test-threads=1
  timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-fft --features system --lib --locked \
      distributed::unified::tests::collective_agreement_rank_asymmetry_and_in_place_poison \
      -- --exact --ignored --nocapture --test-threads=1
  timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-fft --features system --lib --locked \
      distributed::unified::tests::collection_words_and_options_follow_the_wire_format \
      -- --exact --ignored --nocapture --test-threads=1
  # Route planning and request resolution against the route kernels, one
  # MPI initialization per test.
  for test in ordered_routes_and_folds_follow_the_route_kernels \
      unified_routes_follow_the_route_kernels r2r_requests_follow_the_request_kernels \
      dht_requests_follow_the_request_kernels \
      fft_constructors_resolve_the_request_before_the_engine; do
    timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
      cargo test -p pencil-fft --features system --lib --locked \
        "distributed::unified::tests::$test" -- --exact --ignored --nocapture --test-threads=1
  done
done

# Keep timeouts on noncollective local_transpose too so deadlocks fail fast.
for suite in topology pencil array many local_transpose; do
  for n in 1 4; do
    timeout --kill-after=5s 120s mpiexec -n "$n" \
      cargo test -p pencil-array --test "$suite" --locked -- --nocapture --test-threads=1
  done
done
for suite in alltoallv_transpose collectives; do
  for n in 1 4 6; do
    timeout --kill-after=5s 120s mpiexec -n "$n" \
      cargo test -p pencil-array --test "$suite" --locked -- --nocapture --test-threads=1
  done
done

cargo doc --workspace --no-deps --locked
cargo doc -p pencil-fft --features system --no-deps --locked
cargo test --workspace --doc --locked -- --show-output
cargo test -p pencil-fft --features system --doc --locked -- --show-output
# Two unbound ranks, up to two CPU threads per rank, including native FFTW.
.github/scripts/mpi-matrix.sh rust-hybrid

# One test binary per MPI launch, with a single MPI initialization per rank.
for n in 1 4 6; do
  for suite in distributed_unified_c2c distributed_unified_real distributed_unified_no_alloc \
      distributed_r2r collections; do
    timeout --kill-after=5s 240s mpiexec --oversubscribe -n "$n" \
      cargo test -p pencil-fft --features system --test "$suite" \
        --locked -- --nocapture --test-threads=1 || exit 1
  done
  # The same plans on a caller-supplied FFTW engine: numeric agreement with the
  # CPU reference, a known DC value, a real length of one, a steady-state
  # allocation count on the borrowed engine, and the agreed rejection of engines
  # that differ in provider, planning mode or thread count. Opt-in: it needs a
  # host with both FFTW precisions and the FFTW thread runtime.
  timeout --kill-after=5s 240s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-fft --features system,fftw --test distributed_unified_fftw \
      --locked -- --exact --ignored --nocapture --test-threads=1 || exit 1
done
# Native FFTW local transforms run through tenferro directly; both precisions
# and the thread runtime must be installed.
cargo test -p pencil-fft --features system,fftw --test fftw_local --locked \
  -- --ignored --test-threads=1
# Engine classification and the run's engine check on installed FFTW engines,
# including the rejection of two thread pools.
for test in engine_classification_orders_its_rejections execution_engine_must_match_the_plan_backend; do
  cargo test -p pencil-fft --features system,fftw --lib --locked \
    "distributed::unified::tests::$test" -- --exact --test-threads=1
done
for n in 1 4 6; do
  timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-fft --features system,fftw --lib --locked \
      distributed::unified::tests::fft_constructors_resolve_the_request_before_the_engine \
      -- --exact --ignored --test-threads=1
done
```

`main` is protected by a GitHub ruleset. The ruleset enforces pull requests,
six required checks (`local-fft`, `rust`, `msrv`, `serial-hdf5`, `downstream-communicator`,
and `mpi-io-openmpi4`), and branches up to date with `main` (strict). Required
approvals are 0. `ci.yml` defines all six required checks. Separately,
[Formal Spec](.github/workflows/formal-spec.yml) runs the non-required
`lean-proofs` and `lean-layer-mutations` checks when `spec/**`, a registered Aeneas kernel source listed in
[`spec/aeneas_kernels.tsv`](spec/aeneas_kernels.tsv), or the workflow
itself changes, and on manual dispatch. `lean-proofs-macos` runs only on
manual dispatch and, once the workflow is on `main`, daily on `dev`. The required `rust` check runs
`./spec/check_aeneas_manifests.sh`, which needs no Lean toolchain. The
[Lean proofs](spec/README.md) add no Rust build prerequisites.

Merging also requires an independent review and confirmation that all six
required checks passed on the pull request head. The ruleset does not enforce
these; reviewers do. When a CI job is renamed or removed, the repository owner
updates the ruleset's required checks in the same change.

To run MPI-IO locally on Open MPI 4.1.6, apply the workaround and cover the
dedicated job's one, four, and six ranks (the normal `rust` job also covers the
two-rank case). Each launch runs one exact test function and stops the loop on a
nonzero status:

```bash
export OMPI_MCA_fs_ufs_lock_algorithm=3
for n in 1 4 6; do
  timeout --kill-after=5s 120s mpiexec --oversubscribe -n "$n" \
    cargo test -p pencil-io --no-default-features --features system \
    --test mpi_io --locked mpi_io_preserves_logical_order_and_rejects_bad_files \
    -- --exact --test-threads=1 || exit $?
done
```

Rustdoc tests cover usage examples and compile-time borrowing and visibility
restrictions.

The topology constructors are collective over an MPI intracommunicator. Run
each integration-test binary with one MPI initialization per process, and drop
all topologies and arrays before MPI finalizes.

<a id="migrating-fourier-transforms"></a>
## Compatibility notes for the audit refactors

See the [archived #161..#204 audit record](https://github.com/tensor4all/pencil-rs/blob/c63c5ac7eb864625d3f65a15e16e75f5bf0b1308/docs/worklogs/audit-161-204.md),
[`pencil-array` compatibility notes](crates/pencil-array/README.md#compatibility-notes)
(`AxisPermutation::position_of` -> `inverse_position`, `SpatialRemapError::Pencil`
removal, and `#198` `MpiTopology` `C: Communicator` vs `CommunicatorCollectives`
blanket bound),
[`pencil-fft` compatibility notes](crates/pencil-fft/README.md#compatibility-notes)
(`LocalR2cError::StorageLayoutMismatch` removal and #234/#236/#237 migration to
`tenferro-fft` and `MpiFftPlan`), and
[`pencil-io` compatibility notes](crates/pencil-io/README.md#compatibility-notes)
(error and zero-first `element_count` outcomes).

## Cargo packages

| Package | Purpose |
|---|---|
| [`pencil-array`](crates/pencil-array/README.md) | MPI-distributed arrays, layouts and transposes |
| [`pencil-fft`](crates/pencil-fft/README.md) | Distributed FFTs and R2R/DHT over MPI for `f32`/`f64`, with optional native FFTW; local transforms come from `tenferro-fft` |
| [`pencil-io`](crates/pencil-io/README.md) | MPI-IO by default; optional serial HDF5 without MPI or parallel HDF5 |

See [RELEASING.md](RELEASING.md) for package verification, native prerequisites,
and dependency-ordered publication. Packaging and dry-runs do not upload crates;
actual publication requires explicit confirmation.
