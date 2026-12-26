# pencil-array

MPI-distributed pencil arrays, Cartesian decompositions, local views, global
collectives, and Alltoallv or point-to-point transposes. This crate provides the
array layer; it does not depend on FFT or I/O crates.

Requires Rust 1.96 or newer. The default `system` feature selects rsmpi-rt
0.9.0's system backend (as in `tenferro-mpi`); it needs a native MPI installation
(including headers and `mpicc`) and libclang for MPI bindings. Build and run
against the same MPI implementation. Julia, FFTW, HDF5, and GPUs are not required.
See [Choosing the MPI backend](https://github.com/tensor4all/pencil-rs#choosing-the-mpi-backend); there is no `runtime` backend yet.

Initialize MPI before constructing topologies. Every participating rank must
enter collective construction, transpose, and global reduction operations in
the same order with compatible descriptors. Coordinate local allocation or
validation failures before entering the next collective. Drop MPI-owned objects
before MPI finalization. See the API documentation for individual contracts.

## Caller-owned transpose workers

`LocalTransposePlan`, `AllToAllvTransposePlan`, and `PointToPointTransposePlan`
accept a `pencil_array::threadteam::Exec` as the last argument of
`execute_views_with_exec` and `execute_in_place_with_exec`. The in-place calls
use `TransposeWorkspace`. Distributed plans also provide
`execute_views_with_timing_and_exec` and `execute_in_place_with_timing_and_exec`.
These entry points require `Send + Sync` elements. The original methods keep
their serial bounds and behavior.

Enable `threadteam/parallel` in the application to use a team. The standalone
array dependency disables `threadteam`'s default features. Large local copies
and distributed unpacking can use the caller's workers. MPI, packing, and
callbacks stay on the calling thread. Request at least `MPI_THREAD_FUNNELED`
and run collective operations and MPI object drops on the initializing thread.

## Compatibility notes

`AxisPermutation::position_of` was removed in #201. Use `inverse_position`,
which returns the same result, including `AxisError::OutOfBounds` for an axis
validated against a different dimension. `SpatialRemapError::Pencil` was
removed in #200 because neither `prepare` nor `apply_views` constructed it.

`MpiTopology::new` and `MpiTopology::auto` still take `C: Communicator` (#198).
`rsmpi-rt` 0.9.0 implements `CommunicatorCollectives` for every `Communicator`,
so callers need no change unless a future `rsmpi-rt` drops that blanket
implementation. This repository keeps no `CHANGELOG`, so these notes record
the migration.

## Column-major storage contract

Array logical shapes are `[spatial..., extra...]`; physical memory shapes are
`[permuted spatial..., extra...]`, with the first physical axis varying fastest.
For each extra index, its spatial block is contiguous; extra indices themselves
use column-major order and are not permuted or distributed. `pencil.permutation()`
only permutes spatial axes. `Pencil::new_default` distributes the trailing `M`
spatial axes while preserving the topology grid and rank order: Cartesian
ranks are numbered with the last topology grid axis fastest, so a caller whose
partition numbers ranks differently must not assume the default layout. Call
`Pencil::check_local_ranges(expected)` collectively with this rank's expected
`[Range<usize>; N]` before filling an array; it returns
`PencilError::LocalRangesMismatch` on every rank when any rank's block differs,
including equal-length blocks in the wrong rank order.

`from_vec`, `as_slice`, external views, `ManyPencilArray`, transpose payloads,
and `gather` use this compact column-major contract. This is a breaking layout
change; arbitrary-stride views and a row-major compatibility mode are not
provided. Distributed transforms in `pencil-fft` and v4 single-dataset and
named payloads in `pencil-io` use the same logical layout. The rank-contiguous
v4 format stores physical-order blocks. The native HDF5 boundary reverses the
logical axes once for its C-order dataspace.

## Affine spatial remapping

`SpatialRemapPlan<T, N, M>` maps each destination coordinate `d` to source
coordinate `s[a] = (sign[a] * d[a] + offset[a]) mod global_extent[a]`, with each
sign equal to `-1` or `1`. Offsets are compared as raw `i128` values across
ranks, then reduced modulo the positive extent only while building routes. The
source and destination pencils must share the same rank-local topology object
and global shape, but their decompositions may be unchanged, differ at one
position, or differ at several positions; memory permutations may also differ.
Every extra-shape group uses the same spatial map. Extra axes are unchanged,
and zero-product extra shapes and empty local partitions are supported.

`prepare` and every `apply_views` call are collective on the full Cartesian
communicator. Preparation agrees the fixed operation header, signs, topology
and shape, complete descriptor, owner routes, request counts, received local
indices, payload counts, initialized buffers, and duplicated datatype in that
order. `apply_views` agrees its header and immutable descriptor before checking
view extra shapes and layouts, then packs, performs one payload `Alltoallv`, and
unpacks. Checked view construction is local; callers must collectively agree a
view-construction failure before calling `apply_views`.

The reusable plan owns both pencils, the exact `ExtraShape`, complete immutable
descriptor, owner/index maps, MPI counts/displacements, checked standard
`UserDatatype`, and initialized send/receive buffers. `T` needs only
`Equivalence + Copy`; `buffer_init` initializes work buffers without requiring
`Default`. Apply, including ordinary failed preflight, performs no Rust
allocation and does not call user `Clone`, `Default`, `Equivalence`, or datatype
methods. Ordinary errors preserve source, destination, and all plan contents.
Zero-sized payloads are rejected, as is any peer count or displacement beyond
MPI `Count`; segment ends and total lengths use checked `usize` arithmetic and
may exceed MPI `Count`. Large-message chunking is not provided. The unsafe
`Equivalence` implementation
must accurately describe initialized fields within each `T`; the plan checks
extent and true extent but cannot prove a custom typemap correct. Drop the plan
before MPI finalization. MPI failures, process loss, and arbitrary panics do not
guarantee recovery.

For local DCT, DST, and Hartley transforms, use `tenferro-fft` directly; it
needs no MPI. `pencil-fft`'s `distributed` feature adds this crate and
`tenferro-fft`, and its `fftw` feature is a separate native opt-in that only
takes effect with `system`. For collective storage, use `pencil-io`.

Source license: MIT OR Apache-2.0; see LICENSE-MIT, LICENSE-APACHE, and
NOTICE.md for attribution and the separate licensing obligations of the optional
native FFTW runtime. No Julia runtime or helper package is needed.
