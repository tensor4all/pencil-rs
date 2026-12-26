# pencil-fft

Distributed Fourier, DCT/DST, and Hartley transforms over MPI for real and
complex `f32`/`f64`, built on `pencil-array`. Requires Rust 1.96 or newer.

Every transform kernel comes from `tenferro-fft`. For local, MPI-free
transforms use `tenferro-fft` directly: this crate keeps the shared scalar types
(`FftReal`, `R2rScalar`) and the optional MPI layer, and holds neither a local
transform kernel nor a native FFTW binding of its own.

- Default features: no MPI. Exposes `FftReal` and `R2rScalar`. Local C2C, R2C,
  C2R, DCT/DST-I..IV, and DHT transforms live in `tenferro-fft`.
- `system`: selects `rsmpi-rt` 0.9.0's system backend and implies `distributed`
  (adding MPI, `pencil-array`, and exact crates.io pins of `tenferro-fft` 0.18.0,
  `tenferro-cpu` 0.17.0, and `tenferro-tensor` 0.17.0). Requires native MPI
  headers, `mpicc`, and libclang built and run against one MPI implementation. See
  [Choosing the MPI backend](https://github.com/tensor4all/pencil-rs#choosing-the-mpi-backend).
  No `runtime` backend is offered.
- `distributed`: enables the MPI API without selecting an `rsmpi-rt` backend.
  Enable `system` instead.
- `fftw`: weak feature. Alone it adds no FFTW provider, `tenferro-*` crate, or
  MPI. With `system`, it enables `tenferro-fft`'s native `fftw` backend for all
  Fourier and R2R/DHT families and re-exports `Fftw` and `FftwPlanning`.
  Requires installed `libfftw3.so.3` (`f64`) and `libfftw3f.so.3` (`f32`), plus
  FFTW 3.3.9 or newer with its thread runtime when requesting more than one
  thread. `Fftw::load` loads both precisions up front and returns an error on
  missing runtimes or thread libraries rather than falling back to CPU; stage
  planning failures likewise error during plan construction.

The collective descriptor records all three tenferro versions. Ranks built
with different pins reject each other's plans. See [RELEASING.md](../../RELEASING.md)
for the checks required when updating the pins.

## Distributed transforms

Construct `MpiFftPlan<Tin, Tout, N, M>` collectively from a canonical input
`Pencil`, exact `ExtraShape`, n-axis options (`FftnOptions` for `fftn`,
`rfftn`, `irfftn`; `R2rnOptions` for `r2rn`; `DhtnOptions` for `dhtn`),
`DistributedLayout`, and `Ok(&mut engine)`. The canonical input layout is the
identity permutation with the trailing `M` spatial axes decomposed and the
topology grid's rank order (last topology axis fastest); construction rejects
another decomposition or permutation with `FftError::InvalidInputLayout`, and
execution rejects arrays on another pencil with `FftError::InputLayoutMismatch`
or `FftError::OutputLayoutMismatch`. A caller with its own grid partition should
validate it with `Pencil::check_local_ranges` before filling the canonical
array; a mismatch, including equal-length blocks in a different rank order,
returns `PencilError::LocalRangesMismatch` on every rank instead of a silently
mismapped transform. Pass `&mut engine` after the run
options on every execution. Construction agrees the header, resolved axis mask, norm,
layout, engine descriptor, and local stage preparation under dedicated
operation words so rank-local rejections fail on all ranks instead of hanging.
Every execution re-agrees the descriptor and `MpiFftRunOptions` before the
first write.

Axis lists index logical spatial axes `0..N` (negative values count from `N`,
an empty list selects all spatial axes, and extra axes are never transformed).
`FftnOptions::norm` scales each selected stage in its mathematical direction:
`Backward` divides the positive-sign transform (`inverse_into` for `fftn` and
`rfftn`, `forward_into` for `irfftn`), `Forward` divides the negative-sign
transform, and `Ortho` divides both by the square root of the selected length
product. Same-type plans (`fftn`, `r2rn`, `dhtn`) also provide
`forward_in_place` and `inverse_in_place` over `MpiFftInPlaceArray`.
`allocate_workspace` includes the out-of-place intermediate while
`allocate_in_place_workspace` omits it (rejected out of place with
`FftError::WorkspaceMismatch`).

In real plans, the last listed axis is the real axis (`N - 1` when empty).
`rfftn` requires `shape = None` and outputs `n / 2 + 1` along real extent `n`.
`irfftn` requires `shape` with matching transverse extents and the final real
length `n` (`MpiFftError::InvalidShape` if missing or malformed,
`MpiFftError::Unsupported` if padded or cropped). Complex-to-real runs accept
any spectrum and match local `tenferro-fft`: the imaginary part of DC
(including `n = 1`) and of the even-length Nyquist bin is ignored, while the
final bin of an odd length keeps its imaginary part and non-finite values
propagate. Real plans run out of place only with
`MpiFftWorkspace<Complex<R>, N, M, R>`.

`r2rn` and `dhtn` preserve the element type (`f32`/`f64` real or componentwise
complex, `shape = None`, no mixed families). `r2rn` accepts one `R2rKind` for
all selected axes or one per listed axis; `inverse_into` applies paired kinds
(DCT-II with DCT-III, DST-II with DST-III) while `dhtn` is self-paired.
`R2rNorm::None` leaves both directions unscaled and `R2rNorm::Inverse` divides
both by the logical DFT-length product (`2(n - 1)` for DCT-I, `2(n + 1)` for
DST-I, `2n` for other DCT/DST kinds, `n` for DHT; DCT-I rejects `n = 1` with
`MpiFftError::InvalidShape`). Native FFTW R2R/DHT uses dedicated FFTW
real-to-real kernels rather than complex embeddings.

The caller owns the engine and all CPU workers. Use `CpuEngine::serial()` for
inline work or pass a `tenferro_cpu::Pool` to `CpuEngine::try_new` once per MPI
rank. For hybrid runs call `mpi::initialize_with_threading(Threading::Funneled)`
and check the provided level before starting workers. Keep MPI calls and drops
on the initializing thread. All local workers join before control returns to MPI.
Ranks may use different CPU widths. The plan retains the FFT executor and the
agreed backend, not the engine or a pool. Add `tenferro-cpu` 0.17.0 directly
if your application builds a `Pool`. Non-overlapped transitions borrow the
same team for large local permutations and distributed unpacking. No worker
calls MPI. Packing and unpacking in overlap callbacks remain serial.

Construction warms both directions. Local stages need no new scratch on the
first execution with the warmed engine while the plans and buffers remain
cached. Another compatible engine or a change of width may need its own warm-up.
The plan never changes `CpuEngine::buffer_pool_limit_bytes()`. The default
100 MiB normally covers 1D lane scratch. Set `CpuEngine::set_buffer_pool_limit_bytes`
when larger stages or other users of the pool displace those buffers.

With `system,fftw`, install `Fftw::load(planning, threads)` on the engine.
One FFTW thread allows the CPU team to process lanes in parallel. Multiple
FFTW threads require a single-threaded engine. Ranks must agree on the provider,
planning mode (`Estimate` or `Measure`) and FFTW thread count. Pass setup
failures as `Err` to the constructor so peers also return rather than hang.
A load failure keeps `MpiFftError::Fftw` locally. Inconsistent valid descriptors
return `FftError::CollectiveDescriptorMismatch`.

Execution checks the engine against the plan before any writes. A broken engine
returns `MpiFftError::BrokenEngine`. An unknown or incompatible provider or
nested thread pools return `MpiFftError::Unsupported`. Peers return
`FftError::CollectivePreconditionFailed`. Collections wrap engine errors in
`CollectionError::Member` at index zero, even for empty slices.

`MpiFftRunOptions::timing` populates `MpiFftRunReport::timing` with one slot
per route stage in forward route order (transition `i -> i + 1` in slot `i`,
same-type initial transition in slot `0`, real endpoint redistributions
unslotted) plus this rank's unreduced wall-clock `total` (`None` reads no
clock). `MpiFftRunOptions::overlap` runs eligible local stages inside preceding
out-of-place `PointToPoint` receive callbacks before send waits (recording
callback FFT time in `fft`, excluding it from `transpose`, and leaving
callback-exchange `communication` phase fields zero while non-overlapped
transitions still record them; C2R boundaries stay sequential, in-place or
`AllToAllv` runs return `MpiFftError::Unsupported`, and an overlap
callback panic drains sends so peers return `MpiFftError::PeerPanicked` and
retire the workspace).

`forward_many_into`, `inverse_many_into`, and same-type `forward_many_in_place`
and `inverse_many_in_place` run sequential collections with one workspace.
Collections agree their own operation word, family, count, plan descriptor, and
run options, then preflight every member on every rank before the first write
(rejecting empty slices, preserving arrays and workspace on preflight failure,
reporting zero-based `CollectionError<MpiFftError>` without rolling back
earlier members on execution failure, summing stage timings across completed
members, and aborting MPI on member panics).

All distributed plans share `pencil-array`'s logical `[spatial..., extra...]`
column-major layout (`pencil-io` v4 single-dataset and named payloads match
that logical order, whereas rank-contiguous v4 stores physical rank blocks).
Coordinate local allocation failures before the next collective and drop all
MPI-owned values before `MPI_Finalize`. The `mpi_directions` example requires
`system`.

## Compatibility notes

Call `tenferro-fft` directly for local C2C, R2C, C2R, DCT/DST-I..IV, and DHT.
`LocalC2cNdPlan` (#234), `LocalC2cPlan` and `LocalR2cPlan` (#236),
`LocalR2rPlan`, `LocalDhtPlan`, `R2rPlan`, `DhtPlan`, `AxisSelection`,
`R2rState`, `FftOverlapError`, and the separate `pencil-fftw` crate (#237),
plus `LocalR2cError::StorageLayoutMismatch` (#161..#204), were removed.
Replace distributed `C2cPlan`, `R2cPlan`, `C2rPlan`, `R2rPlan`, and `DhtPlan`
with `MpiFftPlan` (`fftn`, `rfftn`, `irfftn`, `r2rn`, `dhtn`): list the real
axis last, pass real lengths in `shape` to `irfftn`, use `FftNorm::Backward` or
`FftNorm::Forward` (per-axis Fourier signs, mixed-family plans, legacy aliases,
and per-axis `None` identity stages have no replacement), and configure timing
or overlap via `MpiFftRunOptions`.

No HDF5, GPU, or Julia helper package is required. Source license: MIT OR
Apache-2.0; see LICENSE-MIT, LICENSE-APACHE, and NOTICE.md. FFTW itself is GPL
v2 or later (or separately commercially licensed); dynamic loading is not a GPL
exemption. Evaluate the runtime's terms before distributing FFTW-backed
software.
