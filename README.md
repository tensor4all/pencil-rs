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
same column-major layout as `pencil-array`. The format-8 Julia
reference fixtures and `pencil-io`'s v4 single-dataset and named payloads use
the same logical contract; the rank-contiguous v4 format instead stores each
rank's physical-order block. There is no row-major compatibility mode or
persisted-data backward-compatibility promise. See
[`docs/worklogs/column-major-v4-recovery.md`](docs/worklogs/column-major-v4-recovery.md)
for the migration record and its verification status.

`LocalTransposePlan` provides process-local memory-axis permutations. `AllToAllvTransposePlan` and
`PointToPointTransposePlan` provide checked distributed redistribution through
out-of-place views and shared-storage in-place execution. `SpatialRemapPlan`
provides reusable affine per-axis sign/offset remapping across arbitrary pencil
decompositions, with collective descriptor checks and allocation-free apply.

## Unified distributed FFT plan

Enable `pencil-fft/system` for `MpiFftPlan<Tin, Tout, N, M>`. The collective
constructors take the
canonical input pencil, the exact `ExtraShape`, the backend's n-axis options,
and `DistributedLayout`. Use `fftn` for complex-to-complex, `rfftn` for
real-to-complex, and `irfftn` for standalone complex-to-real. Use `r2rn` for
separable cosine or sine transforms and `dhtn` for the separable Hartley
transform. A plan does not mix transform families. Allocate the workspace with
`allocate_workspace`, or `allocate_in_place_workspace` for a carrier. Then run
`forward_into`/`inverse_into` or `forward_in_place`/`inverse_in_place`.

`pencil-fft` re-exports `FftNorm`, `FftnOptions`, `R2rNorm`, `R2rnOptions`,
`DhtnOptions`, and `R2rKind` behind `distributed`. Axis lists index the logical
spatial axes `0..N`. A negative value counts from `N`, an empty list selects
every spatial axis, and extra axes are never transformed. A repeated or out-of-range axis is
an error. Only `irfftn` accepts `shape`.

`r2rn` and `dhtn` keep the element type. They support real and complex
`f32`/`f64` on the CPU. `r2rn` uses one kind for all selected axes or one kind
per listed axis in that order. Its default is DCT-II. To name other kinds, use
`R2rKind`, re-exported from `tenferro_fft` under `distributed`.
`inverse_into` applies the paired kind for DCT or DST, and the same transform
for DHT. `R2rNorm::None` (default) leaves both directions unscaled and
`R2rNorm::Inverse` scales both by the reciprocal of the product of the logical
DFT lengths. The per-axis length is `2(n - 1)` for DCT-I, `2(n + 1)` for DST-I,
`2n` for the other cosine or sine kinds, and `n` for DHT.

`FftnOptions::norm` applies to each selected axis in the mathematical transform
direction. `Backward` divides the positive-sign transform by the product of
the selected lengths, `Forward` divides the negative-sign transform, and
`Ortho` divides both by the square root of that product. The positive-sign
method is `inverse_into` for `fftn` and `rfftn`, but `forward_into` for
`irfftn`. There is no `backward` method.

In a real plan the last listed axis is the real axis (`N - 1` for an empty
list). `rfftn` transforms it first and its output extent is `n / 2 + 1` for the
real extent `n`; it takes no `shape`. `irfftn` requires `shape` with one output
length per listed axis in the listed order: every transverse length equals its
input extent, and the last one is the real length `n`, whose input extent must
be `n / 2 + 1`, so the two real lengths of one half-spectrum extent stay
distinct; a missing or malformed `shape` returns `MpiFftError::InvalidShape`
and a padded or cropped one `MpiFftError::Unsupported`.

After the transverse inverse stages and before writing real output, a
complex-to-real run checks each extra batch's DC plane and, for even real
lengths, Nyquist plane across all ranks. All components must be finite. Each
plane must satisfy either the absolute imaginary bound or the relative L2
bound. Otherwise every rank returns `MpiFftError::InvalidSpectrum` and the
output is unchanged. The final bin is unconstrained for odd lengths greater
than one. At length one, it is DC and is checked. Real plans run out of place
only, with `MpiFftWorkspace<Complex<R>, N, M, R>`.

Plans with equal input and output element types also provide
`forward_in_place` and `inverse_in_place` over an `MpiFftInPlaceArray` carrier;
`allocate_workspace` also reserves the out-of-place intermediate, and
`allocate_in_place_workspace` leaves it out because an in-place run never reads
it, so the in-place methods accept either workspace and the out-of-place methods
reject the second with `FftError::WorkspaceMismatch`.
`MpiFftError` is the single error type, and `MpiFftRunReport` carries the
per-stage timings that `MpiFftRunOptions::timing` asks for. Timing has one slot
per route stage in forward route order, in both directions, with the transition
between stages `i` and `i + 1` in slot `i`. A same-type plan reports its initial
transition in slot 0. R2C and C2R leave endpoint redistributions out of the
slots. The run total is this rank's wall-clock duration of the whole call. It
includes descriptor agreement, preflight, copies, and closing agreement. Timing
is never reduced across ranks. With timing off, a run reads no clock and
reports `None`.
Construction agrees the header first, then the resolved axis mask, the norm, the
layout and the remaining descriptor words, then the local preparation under its
own operation word, so a rank-local rejection fails on every rank instead of
hanging; every execution re-agrees the descriptor plus the run options before
the first write.

`MpiFftRunOptions::overlap` runs eligible local stages after point-to-point
receive unpacking and before the send wait. The real-to-complex stage can
run in this callback. The complex-to-real stage waits until after the
collective spectrum check. Local transitions and transitions without a
following FFT stay sequential. In-place and Alltoallv runs reject overlap
before writing. Stage errors retain the collective error contract. If a
callback panics, the transport drains sends before the origin unwinds and
peers return `MpiFftError::PeerPanicked`. Use a new workspace after that panic.
When timing is enabled, `transpose` excludes the callback's FFT time. The
FFT time goes in the FFT stage's slot. The callback transport reports no
per-phase `communication` times for that transition.

The local stage folds the buffer into `[leading, line, trailing]` in column-major
order. For R2R and DHT, construction warms `r2r_into` and `dht_into` for both
directions and the final partial batch. Each call processes up to eight lines.
Contiguous out-of-place calls borrow the input and output directly. In-place
or strided calls reuse two disjoint column-major buffers of at most eight lines
each, not a second full-array buffer.
The allocation tests compare the first and later calls with a zero-extent
control, including at logical rank 9 and real length 1. For real length 1,
construction first warms a length-four transform. The backend's pool does not
retain released buffers of capacity one.

All five constructors build a serial engine. Their `*_with_engine` variants
take the caller's engine instead, as a
`Result<CpuEngine, MpiFftError>`: pass
`Fftw::load(planning, threads).map(|fftw| { let mut engine = CpuEngine::serial(); fftw.install(&mut engine); engine }).map_err(MpiFftError::from)`
to run the stages on FFTW, `Ok(engine)` for an engine that is already set up.
`CpuEngine` is re-exported behind `distributed`, `Fftw` and `FftwPlanning`
behind `distributed,fftw`. The engine must be serial, because the route is
rank-local and an FFTW plan takes its own thread count; the plan takes the
engine over, raises its buffer retention so a warmed stage stays allocation
free, and refuses a non-serial engine or a provider this build cannot identify
with `MpiFftError::Unsupported`. The provider kind, its planning mode and its
thread count are agreed in the descriptor, so ranks that pass differently
configured engines fail with `FftError::CollectiveDescriptorMismatch`, and a
rank whose provider load failed keeps its own `MpiFftError::Fftw` while its
peers return `FftError::CollectivePreconditionFailed`. Pass the `Result` to the
constructor rather than returning early on this rank. `Fftw::load` needs both
native precisions. A requested thread count above one needs FFTW 3.3.9 or
later with the thread runtime. Run native comparisons in separate MPI
processes. `r2rn_with_engine` and `dhtn_with_engine` accept an FFTW provider on
the same terms as the Fourier families: native DCT, DST, and Hartley stages run
on `tenferro-fft`'s `fftw` backend.

The distributed backend is pinned by git revision (`tenferro-fft`,
`tenferro-cpu`, `tenferro-tensor` at `71a5317`) because the published
`tenferro-fft` 0.13.0 lacks the in-place C2C entry points, the borrowed-view
1-axis executor, and native `fftw` R2R/DHT that this crate needs. `pencil-fft`
with `distributed` therefore cannot be published until tenferro 0.14 is
available; re-check that prerequisite (A4) before the first publication. The
`local-fft` CI job checks three dependency trees: `--no-default-features`
resolves no `tenferro-*` package and no MPI, `--features fftw` is a weak feature
that alone resolves no `tenferro-*` package and no MPI, and
`--features system,fftw` resolves `tenferro-fft` with its `fftw` feature.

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

`MpiFftPlan` provides `forward_many_into` and `inverse_many_into` for all five
families, plus `forward_many_in_place` and `inverse_many_in_place` where its
input and output types agree. Collections take standard slices of separate
arrays and reuse one plan-bound workspace sequentially; this differs from one
array with `ExtraShape` batch axes. Use standard Rust iterator/`Vec` allocation
rather than a separate collection owner.

A collection call collectively agrees its operation, family, count, complete
plan descriptor and both run options through collection-only operation words, so
a collection and a single call on one communicator are rejected instead of half
executed, then validates every member before the first write. Empty collections
are rejected collectively. Ordinary preflight failures leave all arrays and the
workspace unchanged; a later execution error reports the zero-based member index
through `CollectionError<MpiFftError>` and does not roll back earlier members. An
arbitrary panic during member execution is fail-stop via MPI abort, not a
promise of cross-rank panic recovery or another potentially mismatched
reduction.

With its default `system` feature (which enables its `mpi` API), `pencil-io` also
provides `write_mpi_collection` / `read_mpi_collection`; their HDF5 counterparts
require `system,parallel-hdf5`.
These accept the Cartesian communicator explicitly and view
slices, and store one `[spatial..., extra..., member]` column-major payload
using the existing single-dataset format; the collection member count is the
final combined extra axis. For the MPI collection APIs, each rank's
combined payload is limited to 2147483647 bytes/rank
(`combined_local_elements * scalar_width`; for `f64`, up to 268435455 elements),
not each member separately. If any rank exceeds it, every rank returns
`CollectionIoError::Io(IoError::SizeLimit { what: "MPI local byte count" })`
before payload staging or combined typed storage is allocated; this is not a
whole-file cap. The same combined limit applies to named MPI collection records;
the HDF5 collection paths are not subject to this MPI local byte limit. A
collection read reserves one combined byte-staging payload and decodes every
member directly from it only after native cleanup and agreement succeed, so no
combined typed storage is retained; option-bearing and named collection forms
preserve the same guarantee. `write_mpi_named_collection`, `append_mpi_named_collection`,
`read_mpi_named_collection` and their HDF5 counterparts store one combined named
dataset and accept explicit options. Names, options and all members agree before
payload staging or mutation. These APIs do not pretend several independent
dataset writes are one collection.

## Migrating Fourier transforms

Use `tenferro-fft` directly for every local transform: C2C, R2C, C2R,
DCT/DST-I-IV, and DHT. `LocalR2rPlan`, `LocalDhtPlan`, `R2rPlan`, `DhtPlan`,
the `pencil-fftw` adapter, and this crate's own local kernels were removed in
#237; `tenferro-fft` is their replacement, native `fftw` R2R/DHT included. For
distributed transforms, replace the old per-family plans with `MpiFftPlan`.
`fftn` supports in-place and out-of-place execution. `rfftn` and `irfftn` use
separate real and complex arrays. Move the real axis to the end of the axis
list and supply its original length to `irfftn`. Per-axis Fourier signs,
mixed-family plans, `AxisSelection`, and the legacy alias names have no
replacement. See the [migration notes](crates/pencil-fft/README.md#compatibility-notes)
and the [MPI example](crates/pencil-fft/examples/mpi_directions.rs).

## Distributed R2R DCT/DST

`r2rn` and `dhtn` on `MpiFftPlan` are the only R2R/DHT entry points. A plan
carries one family, so a C2C/R2R or R2C/R2R mix is rejected at construction.
`r2rn` takes `R2rnOptions`: axes index the logical spatial axes like the other
families, and one `R2rKind` applies to every selected axis or one kind per
listed axis in that order. `dhtn` takes `DhtnOptions` and no kind. An empty axis
list selects every spatial axis. `shape` is `None` for both, and the element
type is preserved. Real and complex `f32`/`f64` run on the CPU and, with
`system,fftw`, on native FFTW.

`R2rNorm::None` (the default) leaves both raw directions unscaled.
`R2rNorm::Inverse` scales both by the reciprocal of the product of the logical
transform lengths, and the inverse direction applies the paired kind itself, so
DCT-II inverts as DCT-III and DST-II as DST-III. DHT is self-paired. The
per-axis length is `2(n - 1)` for DCT-I, `2(n + 1)` for DST-I, `2n` for the
other cosine or sine kinds, and `n` for DHT. DCT-I rejects an axis of length
one with `MpiFftError::InvalidShape`.

Out-of-place runs use `forward_into`/`inverse_into` with
`MpiFftWorkspace<T, N, M>`. Same-type plans also provide `forward_in_place`
and `inverse_in_place` over an `MpiFftInPlaceArray` carrier on the same
workspace rules as the Fourier families. Timing and overlap are
`MpiFftRunOptions::timing` and `MpiFftRunOptions::overlap`; an R2R/DHT stage is
a route stage like any other, so the shared slot, overlap and rejection rules
apply. There is no separate R2R/DHT plan, timing, state, or overlap API, and no
`AxisSelection`: a one-axis selection is an axis list of one.

R2R/DHT descriptor agreement includes scalar value kind, precision, every
per-axis kind code, and transport.

## Optional native CPU FFTW backend

Enable `system,fftw` to plan and run every distributed family, R2R/DHT
included, on native FFTW through `tenferro-fft`'s `fftw` backend. `fftw` on its
own is a weak feature: without `system` it enables no FFTW provider, adds no
`tenferro-*` package, and adds no MPI. Enabling the feature does not change the
default provider; a `MpiFftPlan` uses FFTW only through its `*_with_engine`
constructors.

`Fftw::load(planning, threads)` loads both native precisions up front and
returns an installable provider; `Fftw` and `FftwPlanning` are re-exported
behind `distributed,fftw`. `FftwPlanning` keeps `Estimate` and `Measure`. The
retired `pencil-fftw` options have no replacement: `Patient`/`Exhaustive` rigor,
wisdom import/export/forget, `wisdom_only`, a planning time limit,
`conserve_memory`, and `runtime_version` are gone. A requested thread count above
one needs FFTW 3.3.9 or later with its thread runtime, and both the `f32` and
`f64` runtime libraries must be installed whether or not both precisions are
used. A load or planning failure is an error, never a silent CPU fallback.

Native tests are explicitly opt-in and fail if the runtime is unavailable:

```bash
cargo test -p pencil-fft --features system,fftw --test fftw_local -- --ignored --test-threads=1
PENCIL_FFT_BACKEND=fftw tools/fftw-reference/check.sh
PENCIL_FFT_BACKEND=fftw PENCIL_FFT_THREADS=2 tools/fftw-reference/check.sh
```

`fftw_local` covers the local DCT/DST/DHT entry points through `tenferro-fft`
itself, so it exercises the same backend that the distributed native stages
use.

**Licensing:** this project's source is licensed under MIT OR Apache-2.0
(`LICENSE-MIT`, `LICENSE-APACHE`); FFTW is GPL-2.0-or-later or
separately commercially licensed. No FFTW source or binary is vendored.
Dynamic loading is **not** a licensing exemption; FFTW-enabled distributions
must address the applicable terms. See [`NOTICE.md`](NOTICE.md).

## Local Julia/FFTW reference validation

The checker generates Julia 1.12.6 and FFTW.jl 1.10.0 references for the
MPI tests. Historical mixed and signed-axis fixtures are not evidence for
an executable plan in the current API.
The external comparison is explicitly opt-in; normal Rust tests need no Julia.
See [`tools/fftw-reference/README.md`](tools/fftw-reference/README.md) and run
`tools/fftw-reference/check.sh` only when Julia, FFTW.jl, and MPI are locally
available.

## Serial HDF5 without MPI

`pencil-io` can read and write flat slices without MPI or `pencil-array`:

```toml
[dependencies]
pencil-io = { version = "0.1.0", default-features = false, features = ["hdf5"] }
```

A native HDF5 library and headers at version 1.12.1 or newer are required
whenever `hdf5` or `parallel-hdf5` is enabled. For this serial-only setup,
select the serial HDF5 variant (e.g. Debian/Ubuntu's `libhdf5-dev` package at
version 1.12.1 or newer); discovery uses `pkg-config` or `HDF5_DIR`.
The default `system` feature selects the native MPI backend and preserves the
collective API. `parallel-hdf5` enables both `mpi` and `hdf5` plus native MPIO
support, and requires the parallel HDF5 variant built against the same MPI
implementation. Selecting `mpi` alone enables MPI APIs but does not choose a
backend; use `system` for the supported backend. Features are additive, so
another dependency may also activate MPI.

`write_hdf5_serial(path, global_shape, extra_shape, values)` and
`read_hdf5_serial(path, global_shape, extra_shape, destination)` take shape slices
and a complete `IoElement` buffer in logical column-major
`[spatial..., extra...]` order with the first axis fastest. Both return
`Result<(), IoError>`. They use the same single-dataset `/pencil_io_v4/data`
format as parallel HDF5, supporting the six scalar types (`i32`, `i64`,
`f32`, `f64`, and complex `f32`/`f64`). On disk, the native HDF5 C-order
dataspace reverses every logical axis once, so the payload stays logical
column-major while the shape attributes stay logical. Writes exclusively
create new files without overwriting; a returned read error leaves the
destination unchanged. Failed writes may leave a file behind; no rollback or
crash recovery is promised. Named datasets, collections, catalogs, sessions,
and raw input are not part of this serial API. Serial file handles disable HDF5
file locking through a per-file FAPL, but same-file access still requires
external serialization. `HDF5_USE_FILE_LOCKING` can override the per-file
setting; this library does not modify that environment variable. See the
[working slice example](crates/pencil-io/README.md#serial-hdf5-without-mpi).

The focused serial CI checks select only `pencil-io`, not the MPI workspace:

```bash
cargo test -p pencil-io --no-default-features --features hdf5 --profile ci --locked
cargo clippy -p pencil-io --no-default-features --features hdf5 --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p pencil-io --no-default-features --features hdf5 --no-deps --locked
cargo tree -p pencil-io --no-default-features --features hdf5 --edges normal,build --prefix none --locked
# The normal/build tree must contain no mpi, rsmpi-rt, mpi-sys, rsmpi-sys, pencil-array, or build-probe-mpi.
```

## Native collective I/O

With its default `system` feature, `pencil-io` adds collective,
decomposition-independent persistence for `PencilArray` views without changing
`pencil-array` or `pencil-fft`. Its native MPI-IO backend writes one versioned
v4 header and a canonical little-endian column-major payload in logical
`[spatial..., extra...]` order per file, and uses MPI byte-subarray file views
with the element width last; readers stage and validate the complete payload
before mutating the destination. Writes use exclusive file creation and a flushed commit
marker, so incomplete and committed states are reported separately. The format
records type, width, logical shapes, writer process grid, and writer permutation;
writer layout metadata is provenance, not a read-layout requirement, though a
writer grid with more axes than the spatial rank is rejected. Native
cleanup failures that can leave an unrecoverable handle are fail-stop paths via
MPI abort, not recoverable Rust errors.

Open MPI 4.1.6 can lose collective writes; update it or apply the
[workaround](#open-mpi-416-collective-write-data-loss).

MPI local payloads are limited to 2147483647 bytes/rank, checked as
`local_elements * scalar_width` (for `f64`, up to 268435455 elements). If any
rank exceeds the limit, every rank returns the same underlying
`IoError::SizeLimit` with `what == "MPI local byte count"` (wrapped by the
API's error type) before packing or staging that payload.
Collections apply the limit to their combined payload and sessions to each
record; this is not a whole-file or container byte cap. Existing dimension,
start and offset representation limits remain. Normal successful paths still
pack the full local payload and allocate byte or typed staging. The limit does
not apply to HDF5 or metadata-only catalog operations. The API documentation
identifies the wrapper type for each path.

Enable the optional native parallel HDF5 backend with Cargo features
`system,parallel-hdf5`. It stores one versioned dataset at
`/pencil_io_v4/data` in the same logical column-major order and strict scalar or
`{r,i}` compound little-endian type, with typed metadata attributes and the same
incomplete/committed protocol. This is a native self-describing representation,
not Julia PencilIO wire compatibility. The feature requires native parallel
HDF5 >=1.12.1, discoverable by `pkg-config` or `HDF5_DIR`; it is intentionally
not enabled by default. Both APIs are
collective over the view's Cartesian communicator, and every rank must enter
calls in the same order without overlapping another operation on that
communicator. The HDF5 path explicitly creates a dataset-transfer property
list with `H5Pset_dxpl_mpio(..., H5FD_MPIO_COLLECTIVE)`; verify that the HDF5
and MPI builds use compatible binary interfaces. The lockfile's shared
`mpi-sys` dependency does not establish native ABI compatibility. Inspecting
`ldd` output and recording MPI/HDF5 runtime versions identifies the linked
libraries and their provenance; it does not by itself prove ABI compatibility.
Check the binding/header assumptions and exercise native parallel I/O with the
same executable and runtime libraries. Such observations support interoperability
in that tested environment, not a general ABI or memory-safety guarantee.

### Named datasets and append

`write_mpi_named`, `append_mpi_named`, and `read_mpi_named` provide an append-only
multi-dataset container separate from the original single-dataset format.
Append adds a new name; it never overwrites an earlier dataset. Each record has
its own checked framing and commit marker. Earlier committed records remain
readable when a later tail is malformed or incomplete, while further append is
refused until that invalid tail is handled outside this API. There is no
artificial global container byte cap. Each record's local payload is limited to
2147483647 bytes/rank (`local_elements * scalar_width`; for `f64`, up to
268435455 elements), and every rank returns
`NamedIoError::Io(IoError::SizeLimit { what: "MPI local byte count" })` before
packing or staging that record. Native dimension and file-offset limits still
apply. Reads use the same per-record limit and preserve the destination when it
is rejected.

The `parallel-hdf5` counterparts are `write_hdf5_named`, `append_hdf5_named`, and
`read_hdf5_named`. They use `/pencil_io_named_v4` with injectively encoded UTF-8
keys, original-name attributes, and per-dataset metadata/commit markers. Append
opens the file read/write without truncation. Names are keys, not filesystem
paths; duplicate names are rejected before mutation. A named MPI read can
recover earlier committed records from a damaged tail, while append, a strict
catalog, and session `open_append` reject that tail with `InvalidTail`. The v4
MPI file and named-container readers reject v1-v3 top-level formats; there is no
on-disk backward-compatibility promise. `NamedIoError` preserves underlying
`IoError` values, including commit uncertainty. Both backends retain staged
reads that update the destination only after successful cleanup. HDF5 is not a
crash-atomic journal, and neither backend promises process-loss recovery. No
Julia PencilIO wire compatibility is claimed.

### Explicit raw input and I/O controls

`read_mpi_raw(path, view_mut, RawReadOptions)` reads external headerless binary
input. The view supplies type and global shape; options select a byte offset
and native/little/big byte order. The file has no versioned header. File
elements follow canonical logical `[spatial..., extra...]` column-major order
with the first axis fastest; each complex component is decoded separately. Prefixes and trailing records are allowed, but the complete requested
range must fit the file and native count/offset limits. The requested local
payload is subject to the same 2147483647 bytes/rank MPI limit; every rank
returns `IoError::SizeLimit { what: "MPI local byte count" }` before staging,
and the destination remains unchanged. No type, shape, layout or
Julia-wire detection is implied. Existing readers never silently fall back to
this less self-describing format, and failed raw reads preserve the destination.

Additive `*_with_options` APIs for ordinary and named I/O accept `MpiIoOptions`,
`Hdf5ReadOptions`, or `Hdf5WriteOptions`. Builders configure `MpiIoMode`, validated
MPI hints, and (for HDF5 writes) public chunk dimensions in logical order; the
native HDF5 chunk list reverses those axes once. Hints are forwarded to MPI
open/view and HDF5 MPIO properties; the native
implementation may ignore unsupported hints. Chunking uses a real dataset
creation property list, including support for empty extents; it does not expose
dataset resizing or change the existing metadata schema.

HDF5 writes also accept `shuffle(true)` and `deflate(level)` (0 through 9).
Filters require explicit chunks and collective payload writes; level zero still
requests Deflate. Filter availability and encode/decode capabilities are checked
on all ranks before file creation/opening. Unsupported requests fail explicitly,
without silently disabling compression. Empty local ranks still participate in
collective writes for a nonempty global dataset. These are native HDF5 filters,
not a new compression dependency or a guarantee that every dataset shrinks.

`Independent` selects actual independent **payload** transfers, not a one-rank
API: all ranks still enter metadata, validation, commit and cleanup in order.
Same-file modification across jobs or communicators requires external writer
serialization, and reads require stable file contents. No internal file lock or
concurrent-append guarantee is added. Existing entry points retain collective
payloads, null/default hints and their original failure guarantees.

### Dataset catalogs

`read_mpi_catalog`, `read_mpi_named_catalog`, and `read_hdf5_catalog` inspect the
supported formats collectively without reading their data payloads or requiring
an allocated destination array. Pass the Cartesian communicator explicitly.
`DatasetInfo` exposes optional names, `ScalarType`, stored spatial and extra
shapes, and available writer provenance. Extra dimensions are reported verbatim;
a collection component count is not inferred from an ordinary extra axis.

Catalogs are strict snapshots: malformed/incomplete metadata, a bad named-MPI
tail, or an incomplete HDF5 dataset rejects the whole inspection after cleanup.
Existing named reads may still recover a known committed MPI-prefix dataset.
Catalogs do not infer types from raw files or prove payload integrity. HDF5
inspection accepts only the supported hard-link group/dataset structures and does
not follow soft/external links. Native Unix file-path bytes remain supported;
dataset keys themselves remain bounded UTF-8. Catalog size/name/header bounds
are documented in the API.

### Rank-contiguous MPI files

`write_mpi_chunked(path, view, &options)` and
`read_mpi_chunked(path, view_mut, &options)` use a distinct versioned v4
(`PNCHUNK4`) format. Each Cartesian rank stores one contiguous physical-order
little-endian block, and the blocks are concatenated in rank order. This is the
MPI rank-block layout option, not HDF5 dataset chunking, and it differs from the
canonical logical payloads of the single-dataset and named formats. Collective/independent payload mode and MPI
hints use the existing `MpiIoOptions`.

Reads require the writer's exact process grid, ownership, decomposition and
permutation; repartitioning is not supported in this format. Type, shapes,
counts, offsets, payload coverage and exact file length are checked before
payload reads, and destination writes wait for native cleanup agreement.
`read_mpi_chunked_catalog(path, comm, &options)` returns one metadata-only
`DatasetInfo`; its separate API identifies this storage mode. Metadata is
bounded to 1 MiB and each rank's payload to 2147483647 bytes
(`local_elements * scalar_width`; for `f64`, up to 268435455 elements). If any
rank exceeds that payload limit, every rank returns `IoError::SizeLimit { what:
"MPI local byte count" }` before buffer allocation; successful paths still pack
and stage the full local payload. Existing files are never replaced. No Julia
binary/JSON compatibility is implied.

### Persistent parallel file sessions

`MpiFileSession::create(comm, path, &options)`, `open_read` and `open_append`
retain a native MPI file and duplicated communicator across `write_named`,
`read_named`, `catalog` and `flush` calls. They use the named v4
`PIONAM04`/`PIOREC04` container, interoperating with the named path APIs—not
the chunked format. Writes append unique committed names. Read-only sessions can read the
known committed prefix, while append and catalog operations require a complete
valid tail. MPI hints and payload mode are fixed when opening the session. The
2147483647 bytes/rank MPI payload limit applies to each `write_named`/
`read_named` record, not the whole container. A violation makes every rank
return `MpiSessionError::Named(NamedIoError::Io(IoError::SizeLimit { what: "MPI
local byte count" }))` before packing or staging, and the session remains usable
for a later operation.

With `parallel-hdf5`, `Hdf5FileSession::create(path, comm, &options)` and matching
open methods retain the native HDF5 file. `create_group("flow")` followed by
`write("flow/velocity", view, &write_options)` creates real groups/datasets below
`/pencil_io_tree_v4`, not encoded flat names. `read` accepts `Hdf5ReadOptions`;
`catalog` inspects this hierarchy on the retained handle. Dataset filters use
the existing checked options; file hints are fixed at open. Parents must already
exist, and a group call creates only its final component. There is no overwrite,
resize, recursive group creation, or reinterpretation of legacy named keys.
Paths are normalized relative components; soft/external links, wrong object
kinds, hard-link aliases/cycles and incomplete metadata are rejected. Traversal
bounds include depth 32, 65,536 objects, 255-byte components, 4,096-byte paths and
16 MiB of accumulated tree names. Use the session catalog for this namespace;
the older path catalogs retain their original format scope.

**Call `session.close()` collectively before MPI finalization.** Close takes
`&mut self`, allowing a rejected preflight to be corrected and retried. Dropping
an open session is fail-stop, never an implicit rank-local collective close.
Every method agrees on the original borrowed communicator and a unique per-open
identity before using retained native contexts—even two handles for the same
path are distinct. Do not overlap calls on that communicator. Read-only and
ordinary preflight errors leave the session usable; uncertain mutations poison
it until close. Session reads publish after per-operation cleanup agreement;
a later close failure cannot undo earlier successful operations. Old path reads
retain their close-before-destination-update guarantee. External serialization
of same-file writers is still the caller's responsibility.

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

The build uses `rsmpi-rt` 0.9.0 with its `system` backend (see below) and native MPI bindings:

- Rust stable, with a minimum supported Rust version of 1.96; Rust 1.85–1.95 are
  no longer supported
- A C MPI implementation such as Open MPI or MPICH (for `pencil-array`, default
  `pencil-io`, and distributed tests; local `pencil-fft` and serial-only
  `pencil-io` tests do not require MPI)
- `mpicc` and `mpiexec` available on `PATH`
- libclang and its C development headers, required by bindgen while building
  the MPI bindings
- Separately installed `f32` and `f64` FFTW runtime libraries for
  `system,fftw`; plans that ask for more than one thread also need FFTW 3.3.9 or
  later with its thread runtime

### Open MPI 4.1.6 collective-write data loss

CI defines seven jobs across two stacks:

- Six jobs run on Ubuntu 26.04: `local-fft`, `rust`, `msrv`, `serial-hdf5`,
  `downstream-communicator`, and `reference-source-integrity`. `local-fft` and
  `serial-hdf5` have no MPI; `serial-hdf5` uses serial HDF5 only. The workflow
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

The MPI crates use [`rsmpi-rt`](https://crates.io/crates/rsmpi-rt) 0.9.0 under the
library name `mpi`, the same crate and version as `tenferro-mpi`, so an application
using both shares one `Communicator` type and one MPI initialization. Cargo does not
unify 0.8.x with 0.9.x: keep your own direct dependency on the same version.

`rsmpi-rt` needs exactly one backend and refuses to compile without one. The workspace
dependency keeps `default-features = false`, and the backend is chosen by the feature
named `system` (same spelling as `tenferro-mpi`). `pencil-array` and `pencil-io` enable
`system` by default, so a plain `cargo test` works. `pencil-fft` stays MPI-free by
default; its `system` feature implies `distributed`. A downstream that wants to choose
the backend itself opts out of the default:

```toml
pencil-array = { version = "0.1.0", default-features = false, features = ["system"] }
pencil-fft = { version = "0.1.0", features = ["system"] }   # implies `distributed`
mpi = { package = "rsmpi-rt", version = "0.9.0", default-features = false }
```

`system` is rsmpi-rt's `mpi-sys-backend` and needs the native MPI headers, `mpicc`
and libclang at build time. A `runtime` feature (rsmpi-rt's `mpi-native-sys-backend`)
is **not offered**: in rsmpi-rt 0.9.0 it stubs `MPI_Allreduce`, `MPI_Alltoallv`,
`MPI_Cart_create`, `MPI_Dims_create` and the reduction operations that pencil-array
calls, so it has not been tested and does not work for these crates. The old
`mpi-rt-sys-backend`, `MPI_RT_LIB` and `tools/rsmpi-rt.toml` patch no longer exist.
`tools/downstream-check` is a minimal downstream crate with its own `rsmpi-rt`
dependency that passes its communicator into `pencil-array`:

```bash
cd tools/downstream-check
cargo tree -i rsmpi-rt --features system   # exactly one rsmpi-rt v0.9.0
mpiexec -n 2 cargo test --features system
```

Local `pencil-fft` (no features) and serial-only `pencil-io` remain MPI-free.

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
done

timeout --kill-after=5s 120s mpiexec -n 1 cargo test -p pencil-array --test topology --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 4 cargo test -p pencil-array --test topology --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 1 cargo test -p pencil-array --test pencil --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 4 cargo test -p pencil-array --test pencil --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 1 cargo test -p pencil-array --test array --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 4 cargo test -p pencil-array --test array --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 1 cargo test -p pencil-array --test many --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 4 cargo test -p pencil-array --test many --locked -- --nocapture --test-threads=1
# The local operation is noncollective; keep a timeout to catch deadlocks.
timeout --kill-after=5s 120s mpiexec -n 1 cargo test -p pencil-array --test local_transpose --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 4 cargo test -p pencil-array --test local_transpose --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 1 cargo test -p pencil-array --test alltoallv_transpose --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 4 cargo test -p pencil-array --test alltoallv_transpose --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 6 cargo test -p pencil-array --test alltoallv_transpose --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 1 cargo test -p pencil-array --test collectives --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 4 cargo test -p pencil-array --test collectives --locked -- --nocapture --test-threads=1
timeout --kill-after=5s 120s mpiexec -n 6 cargo test -p pencil-array --test collectives --locked -- --nocapture --test-threads=1

cargo doc --workspace --no-deps --locked
cargo doc -p pencil-fft --features system --no-deps --locked
cargo test --workspace --doc --locked -- --show-output
cargo test -p pencil-fft --features system --doc --locked -- --show-output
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
  # allocation count on the adopted engine, and the agreed rejection of engines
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
```

`main` is protected by a GitHub ruleset. The ruleset enforces pull requests,
six required checks (`local-fft`, `rust`, `msrv`, `serial-hdf5`, `downstream-communicator`,
and `mpi-io-openmpi4`), and branches up to date with `main` (strict). Required
approvals are 0. `ci.yml` defines seven jobs; `reference-source-integrity` is
the seventh and is not a required ruleset check. Separately,
`.github/workflows/formal-spec.yml` runs two non-required checks (`lean-proofs`
and `tla-models`) over the standalone formal specifications in [`spec/`](spec/README.md)
when `spec/**` or that workflow changes (or on `workflow_dispatch`); `spec/` is
independent of the Cargo workspace and adds no Rust build prerequisites.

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

## Compatibility notes for the audit refactors

The #161-#204 refactors record their design decisions and
verification status in
[`docs/worklogs/audit-161-204.md`](docs/worklogs/audit-161-204.md). This
repository has no `CHANGELOG`, so that worklog and the crate READMEs are the
migration record. The worklog distinguishes the earlier test matrix from the
checks rerun after the final fixes.

Within #161-#204, only three removals are source-breaking: `pencil-array` removes
`AxisPermutation::position_of` (use `inverse_position`) and the never-produced
`SpatialRemapError::Pencil`, and `pencil-fft` removes the never-produced
`LocalR2cError::StorageLayoutMismatch`.
The remaining changes preserve public
signatures but change some error outcomes in `pencil-io`; the
[`pencil-io` README](crates/pencil-io/README.md#compatibility-notes) lists them.

For the local and distributed Fourier API removals in #234 and #236, and the
local R2R/DHT kernel plus `pencil-fftw` retirement in #237, see the
[`pencil-fft` migration notes](crates/pencil-fft/README.md#compatibility-notes).

#198's triage expected `MpiTopology::new` and `MpiTopology::auto` to narrow from
`C: Communicator` to `C: CommunicatorCollectives`. In this tree they still
require `C: Communicator`; rsmpi-rt 0.9.0 implements `CommunicatorCollectives`
for every `Communicator`, so no caller migration is needed today. If that
blanket implementation is ever removed, callers of those two constructors will
need a communicator that implements `CommunicatorCollectives`.

## Cargo packages

| Package | Purpose |
|---|---|
| [`pencil-array`](crates/pencil-array/README.md) | MPI-distributed arrays, layouts and transposes |
| [`pencil-fft`](crates/pencil-fft/README.md) | Distributed FFTs and R2R/DHT over MPI for `f32`/`f64`, with optional native FFTW; local transforms come from `tenferro-fft` |
| [`pencil-io`](crates/pencil-io/README.md) | MPI-IO by default; optional serial HDF5 without MPI or parallel HDF5 |

See [RELEASING.md](RELEASING.md) for package verification, native prerequisites,
and dependency-ordered publication. Packaging and dry-runs do not upload crates;
actual publication requires explicit confirmation.
